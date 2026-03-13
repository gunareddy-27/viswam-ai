import os
from dotenv import load_dotenv

load_dotenv() # Load environment variables from .env file

import pandas as pd
import speech_recognition as sr
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
from flask import Flask, render_template, request, redirect, flash, send_file, send_from_directory, url_for
from flask_socketio import SocketIO, emit
from werkzeug.utils import secure_filename

# Custom modules
import describe_csv
from quiz import load_quiz
from voice_to_text import transcribe_audio
from text_to_speech import text_to_speech

app = Flask(__name__)
app.secret_key = 'viswam_secret'
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024  # 20 MB
socketio = SocketIO(app, cors_allowed_origins="*")

# === Folders & files ===
UPLOAD_FOLDER = 'uploads'
REPORT_FOLDER = 'reports'
METADATA_FILE = 'metadata.csv'
FEEDBACK_FILE = 'ratings.csv'
LEADERBOARD_FILE = 'leaderboard.csv'

# Ensure necessary directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)
os.makedirs(os.path.join(app.root_path, 'static'), exist_ok=True)

recognizer = sr.Recognizer()
categories = ["FolkSongs", "FolkTales", "Agriculture", "LocalHistory", "Food", "Culture"]

# === Utility Functions ===
def get_file_type(extension):
    """
    Determines the broader file type category based on file extension.
    """
    type_map = {
        'Text': {'txt', 'pdf', 'doc', 'docx', 'rtf', 'odt', 'md'},
        'Audio': {'mp3', 'wav', 'ogg', 'flac', 'm4a', 'aac'},
        'Video': {'mp4', 'mov', 'avi', 'mkv', 'flv', 'wmv'},
        'Images': {'jpg', 'jpeg', 'png', 'gif', 'bmp', 'tiff', 'webp', 'svg'},
        'Spreadsheets': {'csv', 'xls', 'xlsx', 'ods'},
        'Presentations': {'ppt', 'pptx', 'odp'},
        'Archives': {'zip', 'rar', '7z', 'tar', 'gz'},
        'Code': {'py', 'js', 'html', 'css', 'java', 'c', 'cpp', 'php', 'json', 'xml'}
    }
    ext = extension.lower()
    for type_name, extensions in type_map.items():
        if ext in extensions:
            return type_name
    return "Other"

def plot_to_base64(fig):
    """
    Converts a matplotlib figure to a base64 encoded PNG image.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode("utf-8")
    buf.close()
    plt.close(fig) # Close the figure to free up memory
    return img_base64

# === WebSocket for Live Transcription ===
@socketio.on('audio_chunk')
def handle_audio_chunk(data):
    """
    Handles incoming audio chunks for live transcription via WebSocket.
    """
    try:
        audio_data = sr.AudioData(data, sample_rate=16000, sample_width=2)
        text = recognizer.recognize_google(audio_data)
        emit("transcription", {"text": text})
    except sr.UnknownValueError:
        emit("transcription", {"text": "[Unrecognized speech]"})
    except sr.RequestError as e:
        emit("transcription", {"text": f"[API error: {e}]"})

# === Web Routes ===
@app.route('/')
def home():
    """
    Renders the home page.
    """
    return render_template("index.html", categories=categories, quiz_data=load_quiz()[:5]) # Pass sample questions

@app.route('/submit', methods=['GET', 'POST'])
def submit():
    """
    Handles file submission and metadata storage.
    """
    if request.method == 'POST':
        name = request.form['name']
        category = request.form['category']
        district = request.form['district']
        language = request.form['language']
        description = request.form['description']
        file = request.files['file']

        if file and file.filename != '':
            filename = secure_filename(file.filename)
            ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
            type_folder = get_file_type(ext)
            save_path = os.path.join(UPLOAD_FOLDER, type_folder)
            os.makedirs(save_path, exist_ok=True)
            filepath = os.path.join(save_path, filename)
            file.save(filepath)

            metadata = pd.DataFrame([{
                "File Name": filename,
                "Category": category,
                "District": district,
                "Language": language,
                "Description": description,
                "Contributor": name,
                "Type": type_folder,
                "Timestamp": datetime.now().isoformat()
            }])

            if os.path.exists(METADATA_FILE):
                metadata.to_csv(METADATA_FILE, mode='a', index=False, header=False)
            else:
                metadata.to_csv(METADATA_FILE, index=False)

            flash("✅ File uploaded successfully!", "success")
            return render_template("thanks.html", filename=filename, filetype=type_folder)
        else:
            flash("❌ No file selected or invalid file name.", "danger")
            return redirect('/submit')
    return render_template("submit.html", categories=categories)


@app.route('/submissions')
def view_submissions():
    """
    Displays a list of submitted files with search and filtering.
    """
    if not os.path.exists(METADATA_FILE):
        return render_template("submissions.html", records=[], no_submissions=True)

    df = pd.read_csv(METADATA_FILE)
    df.fillna('', inplace=True)

    unique_values = {
        'categories': sorted(df['Category'].unique().tolist()),
        'types': sorted(df['Type'].unique().tolist()),
        'languages': sorted(df['Language'].unique().tolist())
    }

    search_term = request.args.get('search', '').strip().lower()
    filters = {
        'category': request.args.get('category', ''),
        'type': request.args.get('type', ''),
        'language': request.args.get('language', '')
    }

    if search_term:
        df = df[df.apply(lambda row:
                         search_term in str(row['File Name']).lower() or
                         search_term in str(row['Description']).lower() or
                         search_term in str(row['Contributor']).lower(), axis=1)]

    if filters['category']:
        df = df[df['Category'] == filters['category']]
    if filters['type']:
        df = df[df['Type'] == filters['type']]
    if filters['language']:
        df = df[df['Language'] == filters['language']]

    records = df.to_dict(orient='records')
    return render_template("submissions.html",
                           records=records,
                           search_term=request.args.get('search', ''),
                           filters=filters,
                           unique_values=unique_values,
                           no_submissions=False)

@app.route('/delete', methods=['POST'])
def delete_entry():
    """
    Deletes a submission record based on its timestamp.
    """
    timestamp = request.form['timestamp']
    if os.path.exists(METADATA_FILE):
        df = pd.read_csv(METADATA_FILE)
        record_to_delete = df[df['Timestamp'] == timestamp]
        if not record_to_delete.empty:
            filename = record_to_delete.iloc[0]['File Name']
            filetype = record_to_delete.iloc[0]['Type']
            filepath = os.path.join(UPLOAD_FOLDER, filetype, filename)
            if os.path.exists(filepath):
                os.remove(filepath)
                flash(f"✅ File '{filename}' deleted from server.", "success")
            else:
                flash(f"⚠️ File '{filename}' not found on server, but record will be deleted.", "warning")
        
        df = df[df['Timestamp'] != timestamp]
        df.to_csv(METADATA_FILE, index=False)
        flash("✅ Record deleted successfully.", "success")
    return redirect(url_for('view_submissions'))

@app.route('/uploads/<folder>/<filename>')
def uploaded_file(folder, filename):
    """
    Serves uploaded files from specific subfolders.
    """
    return send_from_directory(os.path.join(UPLOAD_FOLDER, folder), filename)

@app.route('/view_csv/<filename>')
def view_csv(filename):
    """
    Displays the content of a CSV file as an HTML table.
    """
    for folder in os.listdir(UPLOAD_FOLDER):
        path = os.path.join(UPLOAD_FOLDER, folder, filename)
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                return render_template('view_csv.html', tables=[df.to_html(classes='table table-bordered')], filename=filename)
            except Exception as e:
                flash(f"❌ Error reading CSV: {e}", "danger")
                return redirect(url_for('view_submissions'))
    return f"<h4>❌ CSV not found: {filename}</h4>"

@app.route('/describe', methods=['GET', 'POST'])
def describe():
    """
    Allows users to upload a CSV and get a statistical description and plots.
    """
    summary, download_file = "", ""
    plots = {'heatmap': None, 'histograms': None, 'boxplot': None}

    if request.method == 'POST':
        file = request.files['csvfile']
        if file and file.filename.endswith('.csv'):
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)

            try:
                short_summary, full_summary, ai_summary = describe_csv.describe_csv(filepath)
                df = pd.read_csv(filepath)
                numeric_df = df.select_dtypes(include='number')

                if numeric_df.shape[1] > 1:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', ax=ax)
                    plots['heatmap'] = plot_to_base64(fig)

                if not numeric_df.empty:
                    fig, axs = plt.subplots(len(numeric_df.columns), 1, figsize=(8, 4 * len(numeric_df.columns)), squeeze=False)
                    for i, col in enumerate(numeric_df.columns):
                        sns.histplot(numeric_df[col], kde=True, ax=axs[i, 0])
                        axs[i, 0].set_title(f"Histogram of {col}")
                    plots['histograms'] = plot_to_base64(fig)

                    fig, axs = plt.subplots(len(numeric_df.columns), 1, figsize=(8, 4 * len(numeric_df.columns)), squeeze=False)
                    for i, col in enumerate(numeric_df.columns):
                        sns.boxplot(x=numeric_df[col], ax=axs[i, 0])
                        axs[i, 0].set_title(f"Boxplot of {col}")
                    plots['boxplot'] = plot_to_base64(fig)

                summary = full_summary
                gpt_summary = ai_summary # Pass the 'Automated/AI' summary
                
                report_filename = file.filename.replace('.csv', '_report.txt')
                report_path = os.path.join(REPORT_FOLDER, report_filename)
                with open(report_path, 'w', encoding='utf-8') as f:
                    # Write both parts to the downloadable report
                    f.write(full_summary)
                    f.write("\n\n" + "="*20 + " AI/Automated Analysis " + "="*20 + "\n")
                    f.write(ai_summary)
                    
                download_file = report_filename

            except Exception as e:
                summary = f"❌ Error processing CSV: {e}"
                flash(f"❌ Error processing CSV: {e}", "danger")
        else:
            flash("❌ Please upload a valid CSV file.", "danger")
            return redirect(url_for('describe'))

    return render_template("describe.html", summary=summary, gpt_summary=locals().get('gpt_summary', ''), download_file=download_file, **plots)

@app.route('/download/<filename>')
def download(filename):
    """
    Allows users to download generated report files.
    """
    return send_file(os.path.join(REPORT_FOLDER, filename), as_attachment=True)

@app.route('/rate', methods=['POST'])
def rate():
    """
    Handles user feedback/ratings for submitted files.
    """
    filename = request.form['filename']
    rating = int(request.form['rating'])
    entry = pd.DataFrame([{"Filename": filename, "Rating": rating, "Time": datetime.now().isoformat()}])
    
    if os.path.exists(FEEDBACK_FILE):
        entry.to_csv(FEEDBACK_FILE, mode='a', index=False, header=False)
    else:
        entry.to_csv(FEEDBACK_FILE, index=False)
        
    flash("✅ Thanks for your feedback!", "success")
    return redirect(url_for('view_submissions'))

@app.route('/leaderboard')
def leaderboard():
    """
    Displays the quiz leaderboard.
    """
    if os.path.exists(LEADERBOARD_FILE):
        df = pd.read_csv(LEADERBOARD_FILE)
        top_scores = df.sort_values(by="Score", ascending=False).head(10)
        return render_template("leaderboard.html", records=top_scores.to_dict(orient='records'))
    return render_template("leaderboard.html", records=None)


# === MODIFIED QUIZ ROUTE ===
# This route now handles quiz display and submission with the correct logic.
@app.route('/quiz', methods=['GET', 'POST'])
def quiz():
    """
    Handles quiz display (with 10 questions) and submission, then updates the leaderboard.
    """
    if request.method == 'POST':
        # --- Logic for processing the submitted quiz ---
        username = request.form['username']
        total_questions = int(request.form['total_questions'])
        score = 0

        # This loop correctly processes answers from fields named 'answer0', 'answer1', etc.
        for i in range(total_questions):
            user_answer = request.form.get(f'answer{i}')
            correct_answer = request.form.get(f'correct{i}')
            if user_answer == correct_answer:
                score += 1
        
        # Save score to leaderboard
        leaderboard_entry = pd.DataFrame([{'Username': username, 'Score': score, 'Time': datetime.now().isoformat()}])
        if os.path.exists(LEADERBOARD_FILE):
            leaderboard_entry.to_csv(LEADERBOARD_FILE, mode='a', header=False, index=False)
        else:
            leaderboard_entry.to_csv(LEADERBOARD_FILE, index=False)
            
        return render_template('quiz_result.html', score=score, total=total_questions, username=username)

    # --- Logic for displaying the quiz (GET request) ---
    all_questions = load_quiz()
    # Slicing the list to show only the first 10 questions
    questions_to_show = all_questions[:10] 
    return render_template("quiz.html", quiz_data=questions_to_show)


@app.route('/voice_to_text', methods=['GET', 'POST'])
def voice_to_text_route():
    """
    Handles audio file upload for transcription.
    """
    transcript = ""
    if request.method == 'POST':
        audio_file = request.files['audio']
        if audio_file and audio_file.filename.endswith(('.mp3', '.wav', '.m4a')):
            path = os.path.join(UPLOAD_FOLDER, secure_filename(audio_file.filename))
            audio_file.save(path)
            transcript = transcribe_audio(path)
        else:
            flash("❌ Please upload an MP3, M4A, or WAV audio file.", "danger")
    return render_template("voice_to_text.html", transcript=transcript)

@app.route('/live_voice')
def live_voice():
    """
    Renders the page for live voice transcription.
    """
    return render_template("live_voice.html")

@app.route('/text_to_speech', methods=['GET', 'POST'])
def tts():
    """
    Converts text to speech, supporting multiple languages.
    """
    audio_file_url = None
    supported_languages = [
        {"code": "en", "name": "English"}, {"code": "te", "name": "Telugu"}, {"code": "hi", "name": "Hindi"},
        {"code": "ta", "name": "Tamil"}, {"code": "kn", "name": "Kannada"}, {"code": "ml", "name": "Malayalam"},
        {"code": "gu", "name": "Gujarati"}, {"code": "mr", "name": "Marathi"}, {"code": "bn", "name": "Bengali"}
    ]

    if request.method == 'POST':
        content = request.form['text']
        selected_lang = request.form.get('language', 'en')

        if not content:
            flash("Please enter text to convert to speech.", "danger")
        else:
            filename = f"tts_output_{datetime.now().strftime('%Y%m%d%H%M%S')}.mp3"
            full_path = os.path.join(app.root_path, 'static', filename)
            
            success = text_to_speech(content, full_path, lang=selected_lang)

            if success:
                audio_file_url = url_for('static', filename=filename)
                flash(f"✅ Text converted to speech!", "success")
            else:
                flash("❌ Could not convert text to speech. Please try again.", "danger")
    
    return render_template("text_to_speech.html", audio_file_url=audio_file_url, languages=supported_languages)


@app.route('/dashboard')
def dashboard():
    """
    Displays a dashboard with visualizations about the submitted data.
    """
    if not os.path.exists(METADATA_FILE):
        flash("No submission data available to generate a dashboard.", "info")
        return render_template("dashboard.html", records_exist=False)

    df_meta = pd.read_csv(METADATA_FILE)
    plots = {}
    stats = {
        'total_submissions': len(df_meta),
        'unique_contributors': df_meta['Contributor'].nunique(),
        'unique_districts': df_meta['District'].nunique()
    }

    if 'Category' in df_meta.columns and not df_meta['Category'].empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        df_meta['Category'].value_counts().plot.pie(autopct='%1.1f%%', startangle=90, ax=ax)
        ax.set_ylabel(''); ax.set_title("Submissions by Category")
        plots['by_category'] = plot_to_base64(fig)

    if 'District' in df_meta.columns and not df_meta['District'].empty:
        fig, ax = plt.subplots(figsize=(10, 7))
        sns.countplot(y=df_meta['District'], order=df_meta['District'].value_counts().index, ax=ax, palette="viridis")
        ax.set_title("Submissions by District"); ax.set_xlabel("Count"); ax.set_ylabel("District")
        plt.tight_layout(); plots['by_district'] = plot_to_base64(fig)

    if 'Timestamp' in df_meta.columns and not df_meta['Timestamp'].empty:
        df_meta['Timestamp'] = pd.to_datetime(df_meta['Timestamp'])
        submissions_over_time = df_meta.set_index('Timestamp').resample('D').size()
        fig, ax = plt.subplots(figsize=(12, 6))
        submissions_over_time.plot(ax=ax, marker='o', linestyle='-')
        ax.set_title("Submission Trend"); ax.set_xlabel("Date"); ax.set_ylabel("Number of Submissions")
        ax.grid(True); plt.tight_layout(); plots['over_time'] = plot_to_base64(fig)

    stats['average_rating'] = "N/A"
    if os.path.exists(FEEDBACK_FILE):
        df_ratings = pd.read_csv(FEEDBACK_FILE)
        if not df_ratings.empty:
            stats['average_rating'] = f"{df_ratings['Rating'].mean():.2f} / 5"
    
    return render_template("dashboard.html", plots=plots, stats=stats, records_exist=True)


@app.route('/content_search', methods=['GET', 'POST'])
def content_search():
    """
    Performs a full-text search within the content of uploaded text-based files.
    """
    results = []
    search_query = ""
    if request.method == 'POST':
        search_query = request.form.get('query', '').strip()
        if search_query:
            searchable_exts = {'.txt', '.md', '.csv', '.html', '.xml', '.json', '.py', '.js'}
            
            for folder in os.listdir(UPLOAD_FOLDER):
                folder_path = os.path.join(UPLOAD_FOLDER, folder)
                if not os.path.isdir(folder_path): continue
                
                for filename in os.listdir(folder_path):
                    _, ext = os.path.splitext(filename)
                    if ext.lower() in searchable_exts:
                        file_path = os.path.join(folder_path, filename)
                        try:
                            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                                for line_num, line in enumerate(f, 1):
                                    if search_query.lower() in line.lower():
                                        results.append({
                                            'filename': filename, 'folder': folder,
                                            'line_num': line_num, 'snippet': line.strip()
                                        })
                                        break
                        except Exception as e:
                            print(f"Could not read {file_path}: {e}")
            
            if not results:
                flash("No results found for your query in any file content.", "info")

    return render_template("content_search.html", results=results, query=search_query)


# === Run ===
if __name__ == '__main__':
    socketio.run(app, debug=True)