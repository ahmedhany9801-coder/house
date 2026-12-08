
# بحط كل المكتبات الي استخدمتها
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import joblib
from pathlib import Path

########################################################################
# دايما بقسم الكود دا عشان لو حبيت اعدل علي اي جزء
# عشان هنا مش بيظهر الايرور   تقدر توصل للايرور بسرعه
########################################################################

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
# بتحدد اسم التاب في المتصفح وأيقونته. لازم تبقى أول أمر Streamlit في الملف

BASE_DIR = Path(__file__).parent
# فولدر الملف ده، منه بنوصل لباقي الملفات

st.image(str(BASE_DIR / "REAL.png"), width=700)
# صورة تعبر عن المشروع، لازم تكون في نفس الفولدر


########################################################################
# تحميل الداتا والموديل
# cache عشان ما يتحملوش تاني مع كل تفاعل في الصفحة
########################################################################

@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "cleaned_real_estate_data.csv")

@st.cache_resource
def load_artifacts():
    return joblib.load(BASE_DIR / "house_model.pkl")

data = load_data()        # هنا بننادي الدالة، وبكده data اتعملت
art = load_artifacts()    # وهنا art اتعمل


########################################################################
# صفحة التحليل
########################################################################

def page_analysis():
    st.header("Analysis")

    st.write(data.head())
    # أول 5 صفوف من الداتا

    # التحليل 1: أغلى 10 مدن
    top_city = data.groupby("City")["Price"].median().sort_values(ascending=False).head(10).reset_index()
    st.plotly_chart(px.bar(top_city, x="City", y="Price", title="Top 10 cities by median price"))

    # التحليل 2: السعر حسب نوع الوحدة
    by_type = data.groupby("Type")["Price"].median().reset_index()
    st.plotly_chart(px.bar(by_type, x="Type", y="Price", title="Median price by type"))


########################################################################
# تجهيز المدخلات والتوقع (نفس خطوات النوت بوك)
########################################################################

def preprocess_input(inputs, art):
    df = pd.DataFrame([inputs])
    # صف واحد من اختيارات المستخدم

    df["Type"] = df["Type"].str.strip().str.title().replace({"Stand Alone Villa": "Standalone Villa"})
    df["Delivery_Term"] = df["Delivery_Term"].str.strip().replace({"Core & Shell": "Not Finished"})
    # نفس تنضيف الخلية 29 في النوت بوك

    df["Total_Rooms"] = df["Bedrooms"] + df["Bathrooms"]
    # نفس الـ feature اللي عملناها في الـ Feature Engineering

    df["Delivery_Term"] = art["oe"].transform(df[["Delivery_Term"]])
    # الـ OrdinalEncoder اللي حفظناه: بيحوّل التشطيب لرقم حسب الترتيب

    df["City"] = df["City"].map(art["city_map"]).fillna(0)
    df["Compound"] = df["Compound"].map(art["compound_map"]).fillna(0)
    # نبدّل المدينة والكومباوند بعدد تكرارهم (من القواميس المحفوظة)

    num_cols = ['Bedrooms', 'Bathrooms', 'Area', 'Level', 'Total_Rooms', 'City', 'Compound']
    df[num_cols] = art["scaler"].transform(df[num_cols])
    # الـ scaling بنفس الـ scaler القديم، وبنفس ترتيب الأعمدة

    df = pd.get_dummies(df, columns=['Furnished', 'Payment_Option', 'Delivery_Date', 'Type'], dtype=int)
    # تحويل الأعمدة النصية لأعمدة 0/1

    return df.reindex(columns=art["columns"], fill_value=0)
    # نرتب الأعمدة زي التدريب، وأي عمود ناقص بياخد 0


def predict_price(inputs, art):
    X_row = preprocess_input(inputs, art)
    return art["model"].predict(X_row)[0]
    # [0] لأن التوقع بيرجع لستة فيها قيمة واحدة


########################################################################
# صفحة التوقع
########################################################################

def get_inputs():
    # بتعرض الحقول وترجّع اللي المستخدم اختاره في قاموس

    # --- أرقام (محدودة بحد أدنى وأقصى) ---
    bedrooms = st.number_input("عدد الغرف", min_value=1, max_value=10, value=3, step=1)
    bathrooms = st.number_input("عدد الحمامات", min_value=1, max_value=10, value=2, step=1)
    area = st.number_input("المساحة (م²)", min_value=20, max_value=2000, value=150, step=10)
    level = st.number_input("الدور", min_value=0, max_value=30, value=3, step=1)

    # --- اختيارات (المستخدم مجبر يختار من قايمتك) ---
    city = st.selectbox("المدينة", sorted(art["city_map"].keys()))
    compound = st.selectbox("الكومباوند", sorted(art["compound_map"].keys()))
    house_type = st.selectbox("نوع الوحدة", sorted(data["Type"].unique()))
    furnished = st.selectbox("مفروش؟", sorted(data["Furnished"].unique()))
    payment = st.selectbox("طريقة الدفع", sorted(data["Payment_Option"].unique()))
    delivery_date = st.selectbox("موعد التسليم", sorted(data["Delivery_Date"].unique()))
    delivery_term = st.selectbox("التشطيب", list(art["oe"].categories_[0]))

    return {
        "Type": house_type, "Bedrooms": bedrooms, "Bathrooms": bathrooms,
        "Area": area, "Furnished": furnished, "Level": level,
        "Compound": compound, "Payment_Option": payment,
        "Delivery_Date": delivery_date, "Delivery_Term": delivery_term,
        "City": city,
    }
    # أسماء المفاتيح نفس أسماء أعمدة الداتا بالظبط


def page_predict():
    st.header("Predict")

    inputs = get_inputs()
    # inputs فيه كل اختيارات المستخدم

    if st.button("توقع السعر"):
        price = predict_price(inputs, art)
        st.success(f"السعر المتوقع: {max(price, 0):,.0f} جنيه")
        # max(price, 0): الموديل الخطي ممكن يطلع رقم سالب، فبنخلّيه صفر على الأقل


########################################################################
# الدش بورد: اختيار الصفحة
########################################################################

page = st.sidebar.radio("Choose the page", ["Analysis", "Predict"])

if page == "Analysis":
    page_analysis()

else:
    page_predict()
