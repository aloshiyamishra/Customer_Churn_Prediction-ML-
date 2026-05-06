import gradio as gr
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv(r"C:\Users\alosh\OneDrive\Desktop\DSDA\Python\files\Python projects\customer_data.csv")
df.columns = df.columns.str.strip().str.lower()

# -----------------------------
# Model
# -----------------------------
df_model = df.drop("customer_id", axis=1)
df_model = pd.get_dummies(df_model, columns=["country","gender"], drop_first=True)

X = df_model.drop("churn", axis=1)
y = df_model["churn"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)
model = LogisticRegression(max_iter=1000)
model.fit(X_train,y_train)

# -----------------------------
# KPI Function
# -----------------------------
def get_kpis(data):
    churn_rate = round(data["churn"].mean()*100,2)
    return (
        len(data),
        churn_rate,
        round(data["age"].mean(),1),
        round(data["balance"].mean(),2),
        round(data["estimated_salary"].mean(),2),
        round(data["active_member"].mean()*100,2)
    )

# -----------------------------
# Risk Table
# -----------------------------
def get_risk_table(data):
    temp = data.copy()
    temp["risk_score"] = model.predict_proba(X.loc[temp.index])[:,1]
    return temp.sort_values("risk_score", ascending=False).head(10)

# -----------------------------
# Dashboard
# -----------------------------
def dashboard(gender, country, active):
    
    temp = df.copy()

    if gender != "All":
        temp = temp[temp["gender"] == gender]
    if country != "All":
        temp = temp[temp["country"] == country]
    if active != "All":
        temp = temp[temp["active_member"] == int(active)]

    k1,k2,k3,k4,k5,k6 = get_kpis(temp)

    # KPI color tags
    churn_status = "🔴 High Risk" if k2 > 25 else "🟢 Healthy"

    # Charts
    fig1 = px.pie(temp, names="churn", title="Churn Distribution")
    ins1 = "Overall churn health indicator. Reduce churn below 20%."

    fig2 = px.histogram(temp, x="age", color="churn")
    ins2 = "Mid-age customers churn more → target them with offers."

    fig3 = px.box(temp, x="churn", y="balance")
    ins3 = "High balance customers leaving → priority retention needed."

    churn_by_products = temp.groupby("products_number")["churn"].mean().reset_index()
    fig4 = px.bar(churn_by_products, x="products_number", y="churn", text_auto=True)
    ins4 = "Single-product users churn most → cross-sell products."

    fig5 = px.histogram(temp, x="credit_score", color="churn", barmode="overlay")
    ins5 = "Low credit score = high churn risk → proactive engagement."

    # Risk Table
    risk_table = get_risk_table(temp)[["credit_score","age","balance","products_number","risk_score"]]

    return (
        f"{k1}",
        f"{k2}% ({churn_status})",
        f"{k3}",
        f"{k4}",
        f"{k5}",
        f"{k6}%",
        fig1,ins1,
        fig2,ins2,
        fig3,ins3,
        fig4,ins4,
        fig5,ins5,
        risk_table
    )

# -----------------------------
# Prediction
# -----------------------------
def predict(*inputs):
    cols = ["credit_score","age","tenure","balance","products_number",
            "credit_card","active_member","estimated_salary"]
    
    input_df = pd.DataFrame([inputs[:8]], columns=cols)

    for col in X.columns:
        if col not in input_df.columns:
            input_df[col]=0

    input_df = input_df[X.columns]

    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    return f"{'Churn' if pred else 'No Churn'} (Risk: {round(prob*100,2)}%)"

# -----------------------------
# PDF REPORT
# -----------------------------
def generate_pdf():

    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet

    doc = SimpleDocTemplate("churn_report.pdf")
    styles = getSampleStyleSheet()

    content = []

    # -----------------------------
    # Title
    # -----------------------------
    content.append(Paragraph("Customer Churn Analysis Report", styles['Title']))
    content.append(Spacer(1, 12))

    content.append(Paragraph(
        "This report provides insights into customer churn patterns and business recommendations.",
        styles['BodyText']
    ))
    content.append(Spacer(1, 20))

    # -----------------------------
    # KPI Section
    # -----------------------------
    total_customers = len(df)
    churn_rate = round(df["churn"].mean()*100, 2)
    avg_age = round(df["age"].mean(), 1)
    avg_balance = round(df["balance"].mean(), 2)
    avg_salary = round(df["estimated_salary"].mean(), 2)

    kpi_data = [
        ["Metric", "Value"],
        ["Total Customers", total_customers],
        ["Churn Rate (%)", churn_rate],
        ["Average Age", avg_age],
        ["Average Balance", avg_balance],
        ["Average Salary", avg_salary],
    ]

    table = Table(kpi_data)
    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.grey),
        ('TEXTCOLOR',(0,0),(-1,0),colors.white),
        ('GRID', (0,0), (-1,-1), 1, colors.black)
    ]))

    content.append(Paragraph("Key Performance Indicators", styles['Heading2']))
    content.append(Spacer(1,10))
    content.append(table)
    content.append(Spacer(1,20))

    # -----------------------------
    # Insights Section
    # -----------------------------
    content.append(Paragraph("Key Insights & Recommendations", styles['Heading2']))
    content.append(Spacer(1,10))

    insights = [
        "1. Customers with only 1 product show highest churn → Cross-selling can improve retention.",
        "2. High balance customers are leaving → Provide premium relationship services.",
        "3. Customers with low credit scores are more likely to churn → Offer flexible financial plans.",
        "4. Mid-age customers show higher churn → Targeted marketing campaigns required.",
        "5. Active members churn less → Increase engagement programs."
    ]

    for ins in insights:
        content.append(Paragraph(ins, styles['BodyText']))
        content.append(Spacer(1,8))

    content.append(Spacer(1,20))

    # -----------------------------
    # Business Recommendations
    # -----------------------------
    content.append(Paragraph("Strategic Recommendations", styles['Heading2']))
    content.append(Spacer(1,10))

    recommendations = [
        "• Implement loyalty and rewards programs",
        "• Cross-sell additional banking products",
        "• Focus on high-value customers with personalized services",
        "• Improve engagement with inactive users",
        "• Monitor high-risk customers using predictive analytics"
    ]

    for rec in recommendations:
        content.append(Paragraph(rec, styles['BodyText']))
        content.append(Spacer(1,8))

    # -----------------------------
    # Build PDF
    # -----------------------------
    doc.build(content)

    return "churn_report.pdf"

# -----------------------------
# UI
# -----------------------------
with gr.Blocks(theme=gr.themes.Soft()) as demo:

    gr.Markdown("# Customer Churn Dashboard")

    with gr.Row():
        gender = gr.Dropdown(["All","Male","Female"], label="Gender")
        country = gr.Dropdown(["All","France","Spain","Germany"], label="Country")
        active = gr.Dropdown(["All","1","0"], label="Active Member")
        btn = gr.Button("Apply Filters")

    # KPI Cards
    with gr.Row():
        k1 = gr.Textbox(label="Total Customers")
        k2 = gr.Textbox(label="Churn Rate")
        k3 = gr.Textbox(label="Avg Age")
        k4 = gr.Textbox(label="Avg Balance")
        k5 = gr.Textbox(label="Avg Salary")
        k6 = gr.Textbox(label="Active Members %")

    # Charts
    with gr.Tab(" Insights"):

        # Row 1
        with gr.Row():
            with gr.Column():
                c1 = gr.Plot()
                t1 = gr.Markdown()   # 👈 Insight BELOW chart
            with gr.Column():
                c2 = gr.Plot()
                t2 = gr.Markdown()

        # Row 2
        with gr.Row():
            with gr.Column():
                c3 = gr.Plot()
                t3 = gr.Markdown()
            with gr.Column():
                c4 = gr.Plot()
                t4 = gr.Markdown()

        # Row 3 (center)
        with gr.Row():
            with gr.Column():
                c5 = gr.Plot()
                t5 = gr.Markdown()

    # Risk Table
    with gr.Tab("⚠️ High Risk Customers"):
        table = gr.Dataframe()

    # Prediction
    with gr.Tab(" Predict"):
        inputs = [
            gr.Slider(300,900,label="Credit Score"),
            gr.Slider(18,80,label="Age"),
            gr.Slider(0,10,label="Tenure"),
            gr.Number(label="Balance"),
            gr.Slider(1,4,label="Products"),
            gr.Radio([0,1],label="Credit Card"),
            gr.Radio([0,1],label="Active"),
            gr.Number(label="Salary"),
        ]
        pred_btn = gr.Button("Predict")
        out = gr.Textbox()

    # Report
    with gr.Tab(" Download Report"):
        pdf_btn = gr.Button("Generate Report")
        file_out = gr.File()

    # Actions
    btn.click(dashboard,
              inputs=[gender,country,active],
              outputs=[k1,k2,k3,k4,k5,k6,
                       c1,t1,c2,t2,c3,t3,c4,t4,c5,t5,
                       table])

    pred_btn.click(predict, inputs=inputs, outputs=out)
    pdf_btn.click(generate_pdf, outputs=file_out)

demo.launch(share=True)