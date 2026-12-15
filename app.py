
# Mengimpor library yang dibutuhkan
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os
# Import untuk evaluasi model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Membuat aplikasi Flask
app = Flask(__name__)

# Menentukan lokasi file dataset
DATA_PATH = os.path.join("data", "hotel_bookings_processed.csv")

# Menentukan lokasi file model
MODEL_PATH = os.path.join("model", "random_forest_hotel.pkl")

# Memuat dataset
df = pd.read_csv(DATA_PATH)

# Memuat model Machine Learning
model_bundle = joblib.load(MODEL_PATH)

model = model_bundle["model"]
encoder = model_bundle["encoder"]
cat_cols = model_bundle["cat_cols"]
num_cols = model_bundle["num_cols"]
feature_columns = model_bundle["feature_columns"]
# Menyimpan hasil evaluasi model Random Forest
model_performance = {
    "accuracy": 85.43,
    "precision": 78.89,
    "recall": 64.26,
    "f1_score": 70.83
}

# Menyimpan nilai Confusion Matrix
confusion_matrix_data = [
    [11817, 826],
    [1716, 3086]
]

# Mengambil tingkat kepentingan setiap fitur dari Random Forest
feature_importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": model.feature_importances_
})

# Mengurutkan fitur dari yang paling berpengaruh
feature_importance = feature_importance.sort_values(
    by="importance",
    ascending=False
)

# Mengambil 10 fitur teratas
top_features = feature_importance.head(10)

feature_labels = top_features["feature"].tolist()
feature_values = top_features["importance"].round(4).tolist()
# Mengambil pilihan kategori dari OneHotEncoder
categorical_options = {}

for i, col in enumerate(cat_cols):
    categorical_options[col] = encoder.categories_[i].tolist()

# Melihat kolom input untuk formulir prediksi
print("Kolom Kategorikal:", cat_cols)
print("Kolom Numerik:", num_cols)

# Halaman utama dashboard
@app.route("/")
def dashboard():
    # Menghitung KPI utama
    total_booking = len(df)
    total_cancelled = int(df["is_canceled"].sum())
    total_not_cancelled = total_booking - total_cancelled

    cancellation_rate = (
        total_cancelled / total_booking * 100
        if total_booking > 0 else 0
    )

    # Data grafik status booking
    booking_status = [
        total_not_cancelled,
        total_cancelled
    ]

    # Data grafik booking berdasarkan bulan
    monthly_booking = (
        df.groupby("arrival_date_month")
        .size()
        .reindex([
            "January", "February", "March", "April",
            "May", "June", "July", "August",
            "September", "October", "November", "December"
        ], fill_value=0)
    )
    
    # Data booking berdasarkan jenis hotel
    hotel_booking = (
        df.groupby("hotel")
        .size()
    )

    hotel_labels = hotel_booking.index.tolist()
    hotel_values = hotel_booking.tolist()
    
    # Analisis pembatalan berdasarkan jenis hotel
    cancellation_by_hotel = (
        
        df.groupby("hotel")["is_canceled"]
        .mean() * 100
    )

    cancellation_labels = cancellation_by_hotel.index.tolist()
    cancellation_values = cancellation_by_hotel.round(2).tolist()
    
    # Analisis booking berdasarkan jenis pelanggan
    customer_booking = (
        df.groupby("customer_type")
        .size()
        .sort_values(ascending=False)
    )

    customer_labels = customer_booking.index.tolist()
    customer_values = customer_booking.tolist()
    
    # Booking berdasarkan market segment
    market_booking = (
        df.groupby("market_segment")
        .size()
        .sort_values(ascending=False)
    )

    market_labels = market_booking.index.tolist()
    market_values = market_booking.tolist()

    return render_template(
        "dashboard.html",
        total_booking=total_booking,
        total_cancelled=total_cancelled,
        total_not_cancelled=total_not_cancelled,
        cancellation_rate=round(cancellation_rate, 2),
        booking_status=booking_status,
        monthly_labels=monthly_booking.index.tolist(),
        monthly_values=monthly_booking.tolist(),
        hotel_labels=hotel_labels,
        hotel_values=hotel_values,
        cancellation_labels=cancellation_labels,
        cancellation_values=cancellation_values,
        customer_labels=customer_labels,
        customer_values=customer_values,
        market_labels=market_labels,
        market_values=market_values,
        # Mengirim hasil evaluasi model ke dashboard
        model_performance=model_performance,
        confusion_matrix_data=confusion_matrix_data,
        # Data Feature Importance
        feature_labels=feature_labels,
        feature_values=feature_values,
        # Data untuk formulir prediksi
        categorical_options=categorical_options,
        num_cols=num_cols
    )

# Route untuk melakukan prediksi booking
@app.route("/predict", methods=["POST"])
def predict():

    # Mengambil input dari formulir
    input_data = {
        col: request.form.get(col)
        for col in cat_cols + num_cols
    }

    # Membuat DataFrame input
    input_df = pd.DataFrame([input_data])

    # Mengubah kolom numerik menjadi angka
    for col in num_cols:
        input_df[col] = pd.to_numeric(input_df[col])

    # Memisahkan fitur kategorikal dan numerik
    input_cat = input_df[cat_cols]
    input_num = input_df[num_cols].reset_index(drop=True)

    # Melakukan encoding
    input_encoded = encoder.transform(input_cat)

    # Menggabungkan fitur numerik dan kategorikal
    input_final = pd.concat([
        input_num,
        pd.DataFrame(input_encoded)
    ], axis=1)

    # Menyesuaikan nama dan urutan fitur
    input_final.columns = input_final.columns.astype(str)
    input_final = input_final.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Melakukan prediksi
    prediction = model.predict(input_final)[0]
    
    # Menghitung probabilitas pembatalan booking
    probabilities = model.predict_proba(input_final)[0]

    # Mengambil probabilitas kelas 1 (booking dibatalkan)
    cancel_index = list(model.classes_).index(1)
    cancellation_probability = round(
        probabilities[cancel_index] * 100, 2
    )

    # Menentukan hasil prediksi
    result = (
        "Berisiko Dibatalkan"
        if prediction == 1
        else "Tidak Berisiko Dibatalkan"
    )

    return render_template(
    "prediction_result.html",
    result=result,
    cancellation_probability=cancellation_probability
    )

# Menjalankan aplikasi
if __name__ == "__main__":
    app.run(debug=True)
