from gtts import gTTS
import os

def text_to_speech(text, output_file, lang='en'):
    """
    Converts text to speech and saves it to an MP3 file.

    Args:
        text (str): The text content to convert.
        output_file (str): The path to save the generated MP3 file.
        lang (str): The language code (e.g., 'en' for English, 'te' for Telugu).
                    See gTTS documentation for full list of supported languages.
    """
    try:
        # Create a gTTS object
        tts = gTTS(text=text, lang=lang, slow=False)

        # Save the audio file
        tts.save(output_file)
        print(f"Text converted to speech and saved to {output_file} in {lang}.")
        return True
    except Exception as e:
        print(f"Error during text-to-speech conversion: {e}")
        # Create an empty file to prevent errors on frontend if conversion fails
        with open(output_file, 'w') as f:
            pass # Create an empty file
        return False