import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Churn Prediction Dashboard",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    processor = joblib.load("processor.joblib")
    model = joblib.load("xgb_model.joblib")
    return processor, model

processor, model = load_artifacts()

st.title("📊 Система прогнозирования оттока и удержания клиентов")
st.markdown("Интерактивный инструмент оценки риска ухода абонента и подбора персонального оффера на базе **XGBoost**.")
st.divider()

with st.sidebar:
    st.header("👤 Профиль клиента")
    
    st.subheader("Договор и финансы")
    contract = st.selectbox("Тип контракта", ["Month-to-month", "One year", "Two year"])
    tenure = st.slider("Срок с компанией (мес.)", 1, 72, 6)
    monthly_charges = st.slider("Ежемесячный платёж ($)", 18.0, 120.0, 85.0, step=0.5)
    payment = st.selectbox("Способ оплаты", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    
    st.subheader("Услуги связи и интернета")
    internet = st.selectbox("Интернет", ["Fiber optic", "DSL", "No"])
    
    disabled_services = (internet == "No")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        online_security = st.toggle("Безопасность", disabled=disabled_services)
        device_protection = st.toggle("Защита устр-в", disabled=disabled_services)
        streaming_tv = st.toggle("Стриминг ТВ", disabled=disabled_services)
    with col_s2:
        online_backup = st.toggle("Облако (Backup)", disabled=disabled_services)
        tech_support = st.toggle("Техподдержка", disabled=disabled_services)
        streaming_movies = st.toggle("Онлайн-кино", disabled=disabled_services)

def bool_to_service(val, internet_type):
    if internet_type == "No":
        return "No internet service"
    return "Yes" if val else "No"

total_charges = tenure * monthly_charges

input_data = pd.DataFrame([{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": tenure,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": internet,
    "OnlineSecurity": bool_to_service(online_security, internet),
    "OnlineBackup": bool_to_service(online_backup, internet),
    "DeviceProtection": bool_to_service(device_protection, internet),
    "TechSupport": bool_to_service(tech_support, internet),
    "StreamingTV": bool_to_service(streaming_tv, internet),
    "StreamingMovies": bool_to_service(streaming_movies, internet),
    "Contract": contract,
    "PaperlessBilling": "Yes",
    "PaymentMethod": payment,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges
}])

services = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
input_data["total_services"] = (input_data[services] == "Yes").sum(axis=1)
input_data["average_check"] = input_data["TotalCharges"] / input_data["tenure"]
input_data["is_high_risk"] = ((input_data["Contract"] == "Month-to-month") & (input_data["InternetService"] == "Fiber optic")).astype(int)

processed_input = processor.transform(input_data)
proba = float(model.predict_proba(processed_input)[0, 1])

col1, col2, col3 = st.columns(3)
with col1:
    st.metric(
        label="Вероятность оттока",
        value=f"{proba * 100:.1f}%",
        delta="Высокий риск" if proba >= 0.5 else "В пределах нормы",
        delta_color="inverse"
    )
with col2:
    st.metric(
        label="Подключено допуслуг",
        value=f"{int(input_data['total_services'].iloc[0])} из 6"
    )
with col3:
    st.metric(
        label="Накопленная выручка (LTV)",
        value=f"${total_charges:,.0f}"
    )

st.write("### Шкала риска ухода")
st.progress(proba)

st.write("### 🎯 Рекомендация для отдела удержания")

if proba < 0.35:
    st.success("**Низкий риск оттока.** Клиент лоялен, дополнительные затраты на удержание не требуются.")
elif proba < 0.50:
    st.warning("**Умеренный риск оттока.** Рекомендуется включить клиента в плановую рассылку с полезными фичами тарифа.")
else:
    if input_data["is_high_risk"].iloc[0] == 1:
        offer = "Скидка 20% при переходе на годовой контракт + бесплатная диагностика линии"
        reason = "Помесячный тариф в сочетании с оптоволокном (главный фактор риска в модели)."
    elif contract == "Month-to-month":
        offer = "Предложить годовой тариф со скидкой 15%"
        reason = "Отсутствие долгосрочного контракта снижает порог ухода к конкурентам."
    elif payment == "Electronic check":
        offer = "Бонус $10 на счёт за подключение автоплатежа"
        reason = "Ручная оплата электронным чеком повышает вероятность отказа при каждом счёте."
    else:
        offer = "Персональный звонок менеджера + пакет из 2 допуслуг на 1 месяц бесплатно"
        reason = "Высокая совокупная вероятность оттока по поведенческим признакам."
        
    st.error(f"**Требуется вмешательство!**\n\n**Рекомендуемый оффер:** {offer}\n\n**Причина:** {reason}")

with st.expander("🔍 Посмотреть сформированный вектор признаков клиента"):
    st.dataframe(input_data, use_container_width=True)
