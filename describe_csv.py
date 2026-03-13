import pandas as pd
import numpy as np
import os

def describe_csv(filepath):
    """Analyze CSV file and return summary"""
    try:
        df = pd.read_csv(filepath)
        
        # Basic info
        num_rows, num_cols = df.shape
        col_info = []
        
        # Column details
        for col in df.columns:
            col_type = str(df[col].dtype)
            unique_count = df[col].nunique()
            
            # Handle sampling safely
            non_empty = df[col].dropna()
            if len(non_empty) > 0:
                sample_size = min(5, len(non_empty))
                sample_values = non_empty.sample(sample_size).tolist()
            else:
                sample_values = []
            
            col_info.append({
                "Column": col,
                "Type": col_type,
                "Unique Values": unique_count,
                "Sample Values": sample_values
            })
        
        # Short summary
        short_summary = f"CSV with {num_rows} rows and {num_cols} columns"
        
        # Full summary
        full_summary = f"Dataset Summary:\n"
        full_summary += f"Rows: {num_rows}\nColumns: {num_cols}\n\n"
        full_summary += "Columns Details:\n"
        
        for info in col_info:
            full_summary += f"- {info['Column']} ({info['Type']}): "
            full_summary += f"{info['Unique Values']} unique values\n"
            if info['Sample Values']:
                samples = ', '.join(map(str, info['Sample Values']))
                full_summary += f"  Samples: {samples}\n"
        
        # "Smart" Statistical Analysis (No API Key Required)
        ai_summary = ""
        
        # 1. Dataset Shape & Overview
        ai_summary += f"📊 **Dataset Overview**\n"
        ai_summary += f"The dataset consists of **{num_rows} records** and **{num_cols} columns**.\n"
        
        # 2. Key Identification
        potential_keys = []
        for col in df.columns:
             if df[col].nunique() == num_rows:
                 potential_keys.append(col)
        if potential_keys:
             ai_summary += f"- **Unique Identifiers**: The column(s) `{', '.join(potential_keys)}` appear to be unique keys for each record.\n"

        # 3. Smart Column Type Detection & Categorical Insights
        ai_summary += f"\n🔍 **Deep Dive**\n"
        
        date_cols = []
        cat_cols = []
        
        for col in df.columns:
            # Check for potential date columns
            if df[col].dtype == 'object':
                try:
                    pd.to_datetime(df[col], errors='raise')
                    date_cols.append(col)
                except:
                    pass
            
            # Check for categorical columns (low cardinality)
            if df[col].nunique() < num_rows * 0.1 and df[col].nunique() < 20:
                cat_cols.append(col)

        if date_cols:
             ai_summary += f"- **Time Series Data**: Detected date/time information in `{', '.join(date_cols)}`. This suggests the data can be analyzed over time.\n"
        
        if cat_cols:
            ai_summary += f"- **Categorical Segments**: Found {len(cat_cols)} likely categorical fields. Top patterns:\n"
            for col in cat_cols[:3]: # Limit to top 3 for brevity
                top_val = df[col].mode()[0]
                freq = df[col].value_counts().iloc[0]
                pct = (freq / num_rows) * 100
                ai_summary += f"  - `{col}`: Most common value is '**{top_val}**' ({pct:.1f}% of data).\n"

        # 4. Numeric Insights & Outliers
        numeric_df = df.select_dtypes(include=[np.number])
        if not numeric_df.empty:
            ai_summary += "\n📈 **Numeric Trends**\n"
            for col in numeric_df.columns:
                mean_val = numeric_df[col].mean()
                std = numeric_df[col].std()
                
                # Simple outlier check (3 sigma)
                outliers = numeric_df[(numeric_df[col] - mean_val).abs() > 3 * std]
                if not outliers.empty:
                    ai_summary += f"- `{col}`: Average is **{mean_val:.2f}**. ⚠️ Found **{len(outliers)} outliers** that deviate significantly from the norm.\n"
                else:
                    ai_summary += f"- `{col}`: Average is **{mean_val:.2f}** with a stable distribution.\n"

             # Correlations
            if len(numeric_df.columns) > 1:
                corr_matrix = numeric_df.corr().abs()
                upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
                high_corr = upper.stack().reset_index()
                high_corr.columns = ['Col1', 'Col2', 'Corr']
                strong_corrs = high_corr[high_corr['Corr'] > 0.8]
                
                if not strong_corrs.empty:
                    ai_summary += "\n🔗 **Key Relationships**\n"
                    for _, row in strong_corrs.iterrows():
                        ai_summary += f"- Strong correlation detected between `{row['Col1']}` and `{row['Col2']}` ({row['Corr']:.2f}).\n"

        # 5. Actionable Recommendations
        ai_summary += f"\n💡 **Recommendations**\n"
        recommendations = []
        
        missing_counts = df.isnull().sum()
        missing_cols = missing_counts[missing_counts > 0]
        
        if not missing_cols.empty:
            recommendations.append("⚠️ **Handle Missing Data**: Several columns have missing values. Consider imputing them with the mean/median or removing incomplete rows before modeling.")
        else:
            recommendations.append("✅ **Data Quality**: The dataset is complete with no missing values. This is excellent for immediate analysis.")
            
        if potential_keys:
            recommendations.append(f"🔑 **Indexing**: Use `{potential_keys[0]}` as your primary index for faster lookups.")
            
        if not numeric_df.empty and strong_corrs.empty:
             recommendations.append("📊 **Feature Engineering**: Numeric features are independent. You might need to create interaction terms to capture complex relationships.")
             
        if not recommendations:
            recommendations.append("🚀 The data looks clean and ready for exploration!")
            
        for rec in recommendations:
            ai_summary += f"- {rec}\n"

        return short_summary, full_summary, ai_summary
        
    except Exception as e:
        error_msg = f"Error reading CSV: {str(e)}"
        return error_msg, error_msg, ""