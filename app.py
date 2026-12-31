import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Page Configuration (Must be the first Streamlit command)
st.set_page_config(
    page_title="Student Lifestyle & QoL Dashboard",
    page_icon="☕",
    layout="wide"
)

# 2. Cache dataset and ML model separately
@st.cache_data
def load_data():
    return pd.read_csv('cleaned_data.csv')

@st.cache_resource
def load_model():
    model = joblib.load('qol_model.joblib')
    cols = joblib.load('qol_model_columns.joblib')
    le = joblib.load('qol_label_encoder.joblib')
    return model, cols, le

df = load_data()
model, model_columns, le = load_model()

# 3. Session State to store user prediction history
if 'prediction_history' not in st.session_state:
    st.session_state['prediction_history'] = []

# Main Title
st.title("Student Lifestyle, Caffeine, Sleep & Quality of Life Dashboard")
st.markdown("**CSC649 — Group CARATS** | Interactive EDA Analytics & AI Quality of Life Predictor")

# 4. Sidebar Filters (Global)
st.sidebar.header("Global Dashboard Filters")

all_programs = sorted(df['Program_Code'].unique())
selected_programs = st.sidebar.multiselect("Select Program Code:", all_programs, default=all_programs)

all_years = sorted(df['Year_Of_Study'].unique())
selected_years = st.sidebar.multiselect("Select Year of Study:", all_years, default=all_years)

min_age, max_age = int(df['Age'].min()), int(df['Age'].max())
age_range = st.sidebar.slider("Select Age Range:", min_age, max_age, (min_age, max_age))

# Filter dataframe dynamically
filtered_df = df[
    (df['Program_Code'].isin(selected_programs)) &
    (df['Year_Of_Study'].isin(selected_years)) &
    (df['Age'] >= age_range[0]) &
    (df['Age'] <= age_range[1])
].copy()

st.sidebar.info(f"Showing **{len(filtered_df)}** of **{len(df)}** student records.")

# 5. Main Tabs
tab_overview, tab_num, tab_cat, tab_predict, tab_raw = st.tabs([
    "Overview & KPIs",
    "Numerical EDA",
    "Categorical EDA",
    "AI QoL Predictor",
    "Raw Data Explorer"
])

# ==========================================
# TAB 1: OVERVIEW & KPIs
# ==========================================
with tab_overview:
    st.subheader("Key Performance Indicators (KPIs)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Students", len(filtered_df))
    c2.metric("Avg Sleep Hours", f"{filtered_df['Sleep_Hours_Per_Night'].mean():.2f} hrs")
    c3.metric("Avg Caffeine Intake", f"{filtered_df['Caffeine_Intake_mg'].mean():.1f} mg")
    c4.metric("Avg Screen Time", f"{filtered_df['Screen_Time_Hours'].mean():.1f} hrs")

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Distribution of Overall Quality of Life**")
        order_qol = ['Low', 'Moderate', 'High']
        qol_counts = filtered_df['Quality_Of_Life'].value_counts().reindex(order_qol).fillna(0)
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(qol_counts.index, qol_counts.values, color=['#d9534f', '#f0ad4e', '#5cb85c'])
        ax.set_ylabel("Number of Students")
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 2, f'{int(h)}', ha='center')
        st.pyplot(fig)

    with col_b:
        st.markdown("**Most Frequent Caffeinated Beverage (C-U1)**")
        bev_counts = filtered_df['Most_Frequent_Beverage'].value_counts()
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.barh(bev_counts.index[::-1], bev_counts.values[::-1], color='#4e79a7')
        ax2.set_xlabel("Number of Students")
        st.pyplot(fig2)

# ==========================================
# TAB 2: NUMERICAL EDA
# ==========================================
with tab_num:
    st.subheader("Numerical-Focused Exploratory Data Analysis")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**N-U1: Distribution of Students' Age (Histogram)**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(filtered_df['Age'], kde=True, bins=15, color='#2b5c8f', ax=ax)
        ax.set_xlabel("Age (Years)")
        st.pyplot(fig)

    with col2:
        st.markdown("**N-U2: Nightly Sleep Hours Distribution (KDE Plot)**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.kdeplot(filtered_df['Sleep_Hours_Per_Night'], fill=True, color='teal', ax=ax)
        ax.set_xlabel("Sleep Hours Per Night")
        st.pyplot(fig)

    st.divider()
    col3, col4 = st.columns(2)
    with col3:
        st.markdown("**N-B1: Screen Time vs. Sleep Hours (Scatter Plot)**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(
            data=filtered_df, x='Screen_Time_Hours', y='Sleep_Hours_Per_Night',
            hue='Quality_Of_Life', alpha=0.7, ax=ax
        )
        st.pyplot(fig)

    with col4:
        st.markdown("**N-B2: Nightly Sleep Hours by Program Code (Box Plot)**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=filtered_df, x='Program_Code', y='Sleep_Hours_Per_Night', ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)

    st.divider()
    st.markdown("**N-M2: Screen Time, Sleep Hours & Exercise Days (Bubble Chart)**")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.scatterplot(
        data=filtered_df, x='Screen_Time_Hours', y='Sleep_Hours_Per_Night',
        size='Exercise_Days_Per_Week', hue='Quality_Of_Life',
        sizes=(30, 300), alpha=0.65, ax=ax
    )
    ax.set_title("Interaction of Screen Time, Sleep Hours, and Exercise Days")
    st.pyplot(fig)

# ==========================================
# TAB 3: CATEGORICAL EDA
# ==========================================
with tab_cat:
    st.subheader("Categorical-Focused Exploratory Data Analysis")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**C-U2: Overall Sleep Quality Proportion (Donut Chart)**")
        sq_counts = filtered_df['Overall_Sleep_Quality'].value_counts()
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.pie(sq_counts.values, labels=sq_counts.index, autopct='%1.1f%%', startangle=90, wedgeprops=dict(width=0.45))
        ax.axis('equal')
        st.pyplot(fig)

    with col2:
        st.markdown("**C-B2: Quality of Life vs Daily Eating Habits (Heatmap)**")
        ct = pd.crosstab(filtered_df['Daily_Eating_Habits'], filtered_df['Quality_Of_Life'])
        fig, ax = plt.subplots(figsize=(5.5, 4))
        sns.heatmap(ct, annot=True, fmt='d', cmap='YlGnBu', ax=ax)
        st.pyplot(fig)

    st.divider()
    st.markdown("**C-B1: Device Use Before Sleep vs Overall Sleep Quality**")
    ct_dev = pd.crosstab(filtered_df['Device_Before_Sleep'], filtered_df['Overall_Sleep_Quality'], normalize='index') * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    ct_dev.plot(kind='bar', stacked=True, ax=ax, colormap='viridis')
    ax.set_ylabel("Percentage (%)")
    plt.xticks(rotation=0)
    st.pyplot(fig)

# ==========================================
# TAB 4: AI QUALITY OF LIFE PREDICTOR
# ==========================================
with tab_predict:
    col_left, col_right = st.columns([1.1, 1])

    with col_left:
        with st.form("qol_prediction_form"):
            st.subheader("Enter Student Lifestyle Profile")
            c1, c2 = st.columns(2)
            with c1:
                age = st.number_input("Age", 18, 40, 22)
                program = st.selectbox("Program Code", sorted(df['Program_Code'].unique()))
                year = st.selectbox("Year of Study", sorted(df['Year_Of_Study'].unique()))
                drinks = st.number_input("Caffeinated Drinks/Day", 0, 10, 2)
                caffeine_mg = st.number_input("Caffeine Intake (mg)", 0, 600, 160)
                beverage = st.selectbox("Most Frequent Beverage", sorted(df['Most_Frequent_Beverage'].unique()))
                last_time = st.selectbox("Last Caffeine Time", sorted(df['Last_Caffeine_Time'].unique()))
                caff_bed = st.selectbox("Caffeine Before Bedtime", sorted(df['Caffeine_Before_Bedtime'].unique()))
                meals = st.slider("Balanced Meals/Day", 1, 5, 3)

            with c2:
                eating = st.selectbox("Daily Eating Habits", ['Low', 'Moderate', 'High'])
                sleep_hrs = st.slider("Sleep Hours/Night", 3.0, 10.0, 6.5, step=0.5)
                sleep_qual = st.selectbox("Overall Sleep Quality", ['Poor', 'Average', 'Good'])
                screen_hrs = st.slider("Screen Time (Hours/Day)", 1, 16, 7)
                device_bed = st.radio("Device Before Sleep", ['Yes', 'No'], horizontal=True)
                activity = st.selectbox("Physical Activity Weekly", sorted(df['Physical_Activity_Weekly'].unique()))
                ex_days = st.slider("Exercise Days/Week", 0, 7, 2)
                study_hrs = st.selectbox("Study Hours/Day", sorted(df['Study_Hours_Per_Day'].unique()))
                energetic = st.selectbox("Feel Energetic Frequency", ['Never', 'Rarely', 'Sometimes', 'Often', 'Always'])
                wellbeing = st.selectbox("Wellbeing Frequency", ['Never', 'Rarely', 'Sometimes', 'Often', 'Always'])

            submitted = st.form_submit_button("Predict Quality of Life", type="primary")

        if submitted:
            act_map = {'30 minutes': 30, '1 hour 30 minutes': 90, 'more than 2 hours': 120}
            stu_map = {'2 hours': 2, '2 to 4 hours': 3, '4 to 6 hours': 5, 'more than 6 hours': 6}
            eng_map = {'Never': 1, 'Rarely': 2, 'Sometimes': 3, 'Often': 4, 'Always': 5}

            raw_input = {
                'Age': age,
                'Program_Code': program,
                'Year_Of_Study': year,
                'Caffeinated_Drinks_Per_Day': drinks,
                'Caffeine_Intake_mg': caffeine_mg,
                'Most_Frequent_Beverage': beverage,
                'Last_Caffeine_Time': last_time,
                'Caffeine_Before_Bedtime': caff_bed,
                'Balance_Meals_Per_Day': meals,
                'Daily_Eating_Habits': eating,
                'Sleep_Hours_Per_Night': sleep_hrs,
                'Overall_Sleep_Quality': sleep_qual,
                'Screen_Time_Hours': screen_hrs,
                'Device_Before_Sleep': device_bed,
                'Physical_Activity_Weekly': activity,
                'Exercise_Days_Per_Week': ex_days,
                'Study_Hours_Per_Day': study_hrs,
                'Feel_Energetic_Frequency': energetic,
                'Wellbeing_Frequency': wellbeing,
                'Activity_Minutes_Num': act_map.get(activity, 30),
                'Study_Hours_Num': stu_map.get(study_hrs, 3),
                'Energetic_Score': eng_map.get(energetic, 3)
            }

            input_df = pd.get_dummies(pd.DataFrame([raw_input]))
            input_df = input_df.reindex(columns=model_columns, fill_value=0)

            pred_idx = model.predict(input_df)[0]
            pred_label = le.inverse_transform([pred_idx])[0]

            if pred_label == 'High':
                st.success(f"Predicted Quality of Life: **{pred_label}**")
            elif pred_label == 'Moderate':
                st.warning(f"Predicted Quality of Life: **{pred_label}**")
            else:
                st.error(f"Predicted Quality of Life: **{pred_label}**")

            st.session_state['prediction_history'].append({
                'Age': age,
                'Sleep (hrs)': sleep_hrs,
                'Caffeine (mg)': caffeine_mg,
                'Screen (hrs)': screen_hrs,
                'Sleep Quality': sleep_qual,
                'Predicted QoL': pred_label
            })

    with col_right:
        st.subheader("Session Prediction Log")
        if st.session_state['prediction_history']:
            hist_df = pd.DataFrame(st.session_state['prediction_history'])
            st.table(hist_df)
            csv_bytes = hist_df.to_csv(index=False).encode('utf-8')
            st.download_button("Download Prediction Log (CSV)", csv_bytes, "qol_predictions.csv", "text/csv")
            if st.button("Clear History"):
                st.session_state['prediction_history'] = []
                st.rerun()
        else:
            st.info("No predictions run yet. Submit the form on the left to build a comparison log.")

# ==========================================
# TAB 5: RAW DATA EXPLORER
# ==========================================
with tab_raw:
    st.subheader("Filtered Dataset Explorer")
    st.table(filtered_df)