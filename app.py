import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt 
import seaborn as sns 
from sklearn.model_selection import train_test_split
import math
import warnings
warnings.filterwarnings("ignore") 

# create function to simple styling
def load_custom_styling():
    st.markdown("""
    <style>
    /* Main app background */
    .main .block-container {
        background-color: #f7f7f7;
        color: #333333; /* Warna teks utama agar kontras */
    }

    /* Sidebar background */
    [data-testid="stSidebar"] {
        background-color: #e1dfdf;
    }

    </style>
    """, unsafe_allow_html=True)
    
# load mode
@st.cache_resource
def load_model():
    try:
        model = joblib.load('model/best_linear_regression_model.joblib')
        return model
    except FileNotFoundError:
        return None


# set page config
st.set_page_config(
    page_title="Prediksi Waktu Pengiriman Makanan",
    page_icon="🛵",
    layout="wide"
)

# load custom styling
load_custom_styling()

# create sidebar navigation
st.sidebar.title("Navigasi")
page = st.sidebar.radio(
    "Pilih Halaman:",
    ["About Data and Prediction", "Data Visualization", "Predict ETA"]
)

# create first page for about data and prediction
if page == "About Data and Prediction":
    # Page Title
    st.title("Prediksi Waktu Pengiriman Makanan 🛵")
    st.write("Aplikasi ini memprediksi Estimasi Waktu Kedatangan (ETA) pengiriman makanan.")

    # About The Data Section
    st.header("Latar Belakang")
    st.markdown("""
    Waktu pengiriman yang tidak akurat menjadi masalah utama dalam industri pengiriman makanan, yang berdampak negatif pada kepuasan pelanggan dan efisiensi operasional. Bagi pelanggan, estimasi waktu kedatangan (ETA) yang andal sangat krusial, dan kesalahan estimasi dapat menurunkan kepercayaan hingga menyebabkan pelanggan beralih ke kompetitor. Dari sisi operasional, kemampuan memprediksi waktu pengiriman secara tepat memungkinkan perusahaan untuk mengoptimalkan penugasan kurir dan meningkatkan efisiensi logistik secara keseluruhan.
    """)

    # Feature Definitions Section
    st.header("Definisi Fitur")
    st.markdown("""
    | Fitur | Definisi |
    |---|---|
    | `order_id` | Pengidentifikasi unik untuk setiap pesanan. |
    | `distance_km` | Jarak pengiriman dalam satuan kilometer. |
    | `weather` | Kondisi cuaca saat pengiriman (Clear, Rainy, Snowy, Foggy, Windy). |
    | `traffic_level` | Kondisi lalu lintas yang dikategorikan sebagai Low, Medium, atau High. |
    | `time_of_day` | Waktu saat pengiriman berlangsung (Morning, Afternoon, Evening, Night). |
    | `vehicle_type` | Jenis kendaraan yang digunakan untuk pengiriman (Bike, Scooter, Car). |
    | `preparation_time_min` | Waktu yang dibutuhkan untuk menyiapkan pesanan dalam satuan menit. |
    | `courier_experience_yrs` | Pengalaman kurir dalam satuan tahun. |
    | `delivery_time_min` | Total waktu pengiriman dalam menit **(variabel target)**. |
    """)
    
    # Objektif
    st.header("Objektif")
    st.markdown("""
                * Membangun beberapa model regresi machine learning untuk memprediksi delivery_time_min berdasarkan fitur-fitur yang tersedia (jarak, cuaca, lalu lintas, dll.).
                * Mengevaluasi dan memilih model dengan performa terbaik yang memiliki tingkat kesalahan prediksi serendah mungkin, diukur menggunakan metrik MAE, RMSE, dan R².
                * Menganalisis dan menginterpretasikan faktor-faktor (fitur) yang paling signifikan dalam memengaruhi prediksi waktu pengiriman.
    """)

# page for data visualization
elif page == "Data Visualization":
    # Page Title
    st.title("Visualisasi Data Eksplorasi")
    st.write("Halaman ini akan menampilkan visualisasi data yang relevan dari proses EDA.")
    
    # load data
    @st.cache_data
    def get_train_set():
        try:
            # get location of raw data
            raw_data_path = 'data/Food_Delivery_Times.csv'
            df = pd.read_csv(raw_data_path)

            # lowercase
            df.columns = df.columns.str.lower()
            df.drop(columns=['order_id'], inplace=True, errors='ignore')

            # impute for consitency
            for col in ['weather', 'traffic_level', 'time_of_day']:
                if col in df.columns:
                    mode_val = df[col].mode()[0]
                    df[col].fillna(mode_val, inplace=True)

            if 'courier_experience_yrs' in df.columns:
                median_val = df['courier_experience_yrs'].median()
                df['courier_experience_yrs'].fillna(median_val, inplace=True)

            # split data
            features = df.drop(columns='delivery_time_min')
            target = df['delivery_time_min']
            X_train, _, y_train, _ = train_test_split(features, target, test_size=0.2, random_state=42)

            train_df = pd.concat([X_train, y_train], axis=1)
            return train_df
        except FileNotFoundError:
            return None

    @st.cache_data
    def get_processed_data():
        try:
            processed_data_path = 'data/processed/train_set_v1.pkl'
            processed_df = joblib.load(processed_data_path)
            return processed_df
        except FileNotFoundError:
            return None


    train_df = get_train_set()
    train_set_v1 = get_processed_data()

    if train_df is not None:
        # First visual
        st.header("Distribusi Level Lalu Lintas Berdasarkan Waktu")

        # Create plot
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.countplot(data=train_df, x='time_of_day', hue='traffic_level', ax=ax, palette='viridis',
                      order=['Morning', 'Afternoon', 'Evening', 'Night'])

        ax.set_xlabel('Waktu')
        ax.set_ylabel('Jumlah Pesanan')

        # show plot
        st.pyplot(fig)

        # Add interpretatin
        st.markdown("""
        **Interpretasi:**
        - **Kondisi 'Low' dan 'Medium' Mendominasi**: Sebagian besar pengiriman terjadi saat kondisi lalu lintas 'Low' atau 'Medium'. Kondisi 'High' secara konsisten menjadi skenario yang paling jarang terjadi.
        - **Perubahan Pola di Malam Hari**: Pada malam hari ('Night'), jumlah total pesanan turun drastis, dan kondisi 'Medium' menjadi lebih umum dibandingkan 'Low', berbeda dengan waktu lainnya.
        """)
        
        # boxplot
        st.header("Distribusi Fitur Numerik Berdasarkan Kategori")
        
        def plot_multiple_boxplots_st(df, list_of_variables, n_cols=3, hue=None):
            n_plots = len(list_of_variables)
            n_rows = math.ceil(n_plots / n_cols)
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 5))
            axes = axes.flatten()

            for i, var in enumerate(list_of_variables):
                ax = axes[i]
                if hue and hue in df.columns:
                    sns.boxplot(y=var, x=hue, data=df, ax=ax, palette="viridis")
                    ax.set_title(f'Boxplot of {var} by {hue}')
                    ax.set_xlabel(hue)
                else:
                    sns.boxplot(y=var, data=df, ax=ax)
                    ax.set_title(f'Boxplot of {var}')
                    ax.set_xlabel('')
                ax.set_ylabel(var)

            for j in range(i + 1, len(axes)):
                fig.delaxes(axes[j])

            plt.tight_layout()
            return fig

        cols_to_plot = ['distance_km', 'preparation_time_min', 'courier_experience_yrs', 'delivery_time_min']

        st.subheader("Berdasarkan Level Lalu Lintas")
        fig_box1 = plot_multiple_boxplots_st(train_df, cols_to_plot, n_cols=4, hue='traffic_level')
        st.pyplot(fig_box1)

        st.subheader("Berdasarkan Cuaca")
        fig_box2 = plot_multiple_boxplots_st(train_df, cols_to_plot, n_cols=4, hue='weather')
        st.pyplot(fig_box2)

        st.subheader("Berdasarkan Waktu")
        fig_box3 = plot_multiple_boxplots_st(train_df, cols_to_plot, n_cols=4, hue='time_of_day')
        st.pyplot(fig_box3)

        st.subheader("Berdasarkan Jenis Kendaraan")
        fig_box4 = plot_multiple_boxplots_st(train_df, cols_to_plot, n_cols=4, hue='vehicle_type')
        st.pyplot(fig_box4)
        
        
        # correlation matirx
        if train_set_v1 is not None:
            st.header("Heatmap Korelasi Antar Fitur")

            # calculate matrix correlation
            correlation_matrix = train_set_v1.corr()

            # create heatmap
            fig_heatmap, ax_heatmap = plt.subplots(figsize=(15, 12))
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", ax=ax_heatmap)
            ax_heatmap.set_title('Heatmap Korelasi Antar Fitur')

            # show in streamlit
            st.pyplot(fig_heatmap)
        else:
            st.warning("File data terproses 'train_set_v1.pkl' tidak ditemukan. Heatmap korelasi tidak dapat ditampilkan.")
            
                    
    else:
        st.error("File data mentah 'Food_Delivery_Time_Prediction.csv' tidak ditemukan di folder 'data/'. Pastikan file tersebut ada untuk menampilkan visualisasi.")



# page for predict
elif page == "Predict ETA":
    # Page Title
    st.title("Prediksi Estimasi Waktu Kedatangan (ETA)")
    st.write("Masukkan detail pesanan untuk mendapatkan prediksi waktu pengiriman.")
    
    # load model
    model = load_model()
    
    if model:
        # Create form for user input
        with st.form("prediction_form"):
            # Create two columns for better layout
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Detail Pengiriman")
                distance = st.number_input("Jarak Pengiriman (km)", min_value=0.1, max_value=50.0, value=5.0, step=0.1)
                prep_time = st.number_input("Waktu Persiapan (menit)", min_value=5, max_value=60, value=15)
                courier_exp = st.number_input("Pengalaman Kurir (tahun)", min_value=0.0, max_value=20.0, value=2.0, step=0.5)

            with col2:
                st.subheader("Kondisi Lingkungan")
                weather = st.selectbox("Kondisi Cuaca", ['Clear', 'Rainy', 'Snowy', 'Windy', 'Foggy'])
                traffic = st.selectbox("Level Lalu Lintas", ['Low', 'Medium', 'High'])
                time_of_day = st.selectbox("Waktu Pengiriman", ['Morning', 'Afternoon', 'Evening', 'Night'])
                vehicle = st.selectbox("Jenis Kendaraan", ['Bike', 'Scooter', 'Car'])

            # Create a submit button
            submit_button = st.form_submit_button(label='Prediksi Waktu Pengiriman')

        if submit_button:
            # preprocessing input user

            # Create a dictionary from the input
            input_data = {
                'distance_km': [distance],
                'preparation_time_min': [prep_time],
                'courier_experience_yrs': [courier_exp],
                'weather': [weather],
                'traffic_level': [traffic],
                'time_of_day': [time_of_day],
                'vehicle_type': [vehicle]
            }
            input_df = pd.DataFrame(input_data)

            # Ordinal Encoding for 'traffic_level'
            traffic_map = {'Low': 0, 'Medium': 1, 'High': 2}
            input_df['traffic_level'] = input_df['traffic_level'].map(traffic_map)

            # One-Hot Encoding for other categoricals
            cols_to_ohe = ['weather', 'time_of_day', 'vehicle_type']
            ohe_df = pd.get_dummies(input_df[cols_to_ohe])
            
            # Combine with original numerical data
            final_df = pd.concat([input_df.drop(columns=cols_to_ohe), ohe_df], axis=1)

            # Ensure all columns from training are present
            training_columns = ['distance_km', 'traffic_level', 'preparation_time_min', 'courier_experience_yrs', 'weather_Clear', 'weather_Foggy', 'weather_Rainy', 'weather_Snowy', 'weather_Windy', 'time_of_day_Afternoon', 'time_of_day_Evening', 'time_of_day_Morning', 'time_of_day_Night', 'vehicle_type_Bike', 'vehicle_type_Car', 'vehicle_type_Scooter']

            # Add missing columns and fill with 0
            for col in training_columns:
                if col not in final_df.columns:
                    final_df[col] = 0
            
            # Reorder columns to match the training data order
            final_df = final_df[training_columns]


            # make prediction
            prediction = model.predict(final_df)
            predicted_time = round(prediction[0], 2)

            # Display the result
            st.success(f"Prediksi Estimasi Waktu Pengiriman adalah **{predicted_time} menit**.")

    else:
        st.error("Model tidak dapat dimuat. Pastikan file 'best_linear_regression.joblib' ada di folder 'model/'.")