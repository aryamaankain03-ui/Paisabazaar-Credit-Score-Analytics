"""Paisabazaar credit score analytics — Streamlit portfolio project."""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="Credit Score Analytics | Aryamaan Kain",
                   page_icon="📊", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1500px; padding-top: 2rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {border: 1px solid #8595a533; border-radius: 14px;
padding: 16px 18px; background: #8595a509;}
[data-testid="stMetricValue"] {font-size: 1.85rem; font-weight: 700;}
[data-testid="stSidebar"] {border-right: 1px solid #8595a533;}
.hero {background: linear-gradient(110deg,#102b42,#164c5c); color:#fff;
padding: 26px 30px; border-radius: 16px; margin-bottom: 20px;}
.hero p {color:#d0e7ed; margin:8px 0 0; font-size:1rem;}
.hero h1 {color:#fff; margin:0; padding:0; font-size:2rem;}
div[data-testid="stPlotlyChart"] {border:1px solid #8595a533; border-radius:14px; padding:6px;}
</style>
""", unsafe_allow_html=True)

SCORES = ["Poor", "Standard", "Good"]
COLORS = {"Poor": "#e05b68", "Standard": "#e6a23c", "Good": "#16a88b"}
PALETTE = ["#337fa5", "#16a88b", "#e6a23c", "#8c78bb", "#e05b68"]
CAT_COLS = ["Occupation", "Payment_of_Min_Amount", "Payment_Behaviour"]
NUM_COLS = [
    "Age", "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts",
    "Num_Credit_Card", "Interest_Rate", "Num_of_Loan", "Delay_from_due_date",
    "Num_of_Delayed_Payment", "Changed_Credit_Limit", "Num_Credit_Inquiries",
    "Outstanding_Debt", "Credit_Utilization_Ratio", "Credit_History_Age",
    "Total_EMI_per_month", "Amount_invested_monthly", "Monthly_Balance"
]
REQUIRED = ["Customer_ID", "Month", "Credit_Score", "Credit_Mix"] + CAT_COLS + NUM_COLS
LABELS = {
    "Credit_Score": "Credit score", "Credit_Mix": "Credit mix",
    "Annual_Income": "Annual income", "Outstanding_Debt": "Outstanding debt",
    "Monthly_Inhand_Salary": "Monthly salary", "Num_of_Loan": "Number of loans",
    "Credit_Utilization_Ratio": "Credit utilization (%)",
    "Credit_History_Age": "Credit history (months)", "Interest_Rate": "Interest rate (%)",
    "Delay_from_due_date": "Payment delay (days)",
    "Num_of_Delayed_Payment": "Delayed payments",
    "EMI_to_Salary_Ratio": "EMI / salary (%)", "Debt_to_Income_Ratio": "Debt / annual income (%)",
    "Payment_of_Min_Amount": "Minimum payment", "Payment_Behaviour": "Payment behaviour"
}
def label(c):
    return LABELS.get(c, c.replace("_", " "))

@st.cache_data(show_spinner=False)
def load_data(source):
    # Deliberately exclude name, SSN and record ID at ingestion.
    df = pd.read_csv(source, usecols=lambda c: c in REQUIRED)
    missing = sorted(set(REQUIRED) - set(df.columns))
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    for c in NUM_COLS + ["Month"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CAT_COLS + ["Credit_Score", "Credit_Mix"]:
        df[c] = df[c].astype("string").str.strip().astype(object)
    before = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=REQUIRED)
    df = df[df.Credit_Score.isin(SCORES) & df.Credit_Mix.isin(["Bad", "Standard", "Good"])
            & (df.Annual_Income > 0) & (df.Monthly_Inhand_Salary > 0)].copy()
    if df.empty:
        raise ValueError("No valid records found.")
    return df, before - len(df)

def encode(df, features=None):
    """Replicate notebook feature engineering, preserving raw tree inputs."""
    x = df.drop(columns=["Customer_ID", "Month", "Credit_Score"], errors="ignore").copy()
    x["Credit_Mix"] = x["Credit_Mix"].map({"Bad": 0, "Standard": 1, "Good": 2})
    # Build full indicator set, then align to training columns for prediction.
    x = pd.get_dummies(x, columns=CAT_COLS, drop_first=features is None, dtype=int)
    x["Debt_to_Income_Ratio"] = x.Outstanding_Debt / x.Annual_Income * 100
    x["EMI_to_Salary_Ratio"] = x.Total_EMI_per_month / x.Monthly_Inhand_Salary * 100
    x["Annual_Income"] = np.log1p(x.Annual_Income)
    x = x.drop(columns="Monthly_Inhand_Salary")
    if features is not None:
        x = x.reindex(columns=features, fill_value=0)
    return x

@st.cache_resource(show_spinner="Rebuilding the notebook's tuned Decision Tree…")
def train_tree(df):
    x = encode(df)
    y = df.Credit_Score.map(dict(zip(SCORES, range(3))))
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
                       .split(x, y, groups=df.Customer_ID))
    model = DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, random_state=42)
    model.fit(x.iloc[train], y.iloc[train])
    pred = model.predict(x.iloc[test])
    report = pd.DataFrame(classification_report(y.iloc[test], pred, labels=[0,1,2],
                           target_names=SCORES, output_dict=True, zero_division=0)).T
    return model, list(x.columns), test, pred, report, confusion_matrix(y.iloc[test], pred, labels=[0,1,2])

def chart(fig, height=355):
    fig.update_layout(height=height, margin=dict(l=20,r=20,t=48,b=30),
                      font=dict(size=13), legend_title_text="",
                      hoverlabel=dict(namelength=-1))
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

def score_bar(frame, x, y, title, **kw):
    return px.bar(frame, x=x, y=y, color="Credit_Score", title=title,
                  color_discrete_map=COLORS, category_orders={"Credit_Score": SCORES},
                  labels=LABELS, **kw)

def mix_chart(d, col, title):
    t = d.groupby([col, "Credit_Score"], observed=True).size().reset_index(name="Records")
    t["Share"] = t.Records / t.groupby(col).Records.transform("sum") * 100
    return score_bar(t, col, "Share", title, hover_data=["Records"]).update_yaxes(title="Share within group (%)", range=[0,100])

def metric_row(d):
    cols = st.columns(5)
    cols[0].metric("Monthly records", f"{len(d):,}")
    cols[1].metric("Unique customers", f"{d.Customer_ID.nunique():,}")
    cols[2].metric("Poor score share", f"{d.Credit_Score.eq('Poor').mean():.1%}")
    cols[3].metric("Avg. outstanding debt", f"{d.Outstanding_Debt.mean():,.0f}")
    cols[4].metric("Avg. delay (days)", f"{d.Delay_from_due_date.mean():.1f}")

def header(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

# Data source: works with the original filename or a sanitized copy.
st.sidebar.title("Credit Analytics")
st.sidebar.caption("Paisabazaar case study • Aryamaan Kain")
base = Path(__file__).resolve().parent
paths = [base / n for n in ("dataset-2(1).csv", "dataset-2.csv", "dataset.csv")]
paths += [base / "upload" / n.name for n in paths]
default = next((p for p in paths if p.is_file()), None)
uploaded = st.sidebar.file_uploader("CSV dataset (optional)", type=["csv"],
                                    help="Choose the project CSV if it is not located beside this script.")
if uploaded is None and default is None:
    header("Credit score analytics", "Explore creditworthiness and financial behaviour")
    st.info("Place dataset-2(1).csv or dataset-2.csv beside this script, or upload it in the sidebar.")
    st.stop()
try:
    df, removed = load_data(uploaded if uploaded is not None else str(default))
except (ValueError, OSError, pd.errors.ParserError) as exc:
    st.error(f"Could not read the dataset: {exc}")
    st.stop()
if removed:
    st.sidebar.warning(f"{removed:,} invalid or incomplete records excluded.")

page = st.sidebar.radio("Navigation", ["Executive overview", "Credit risk analysis",
    "Financial behaviour", "Model performance", "Credit score prediction", "Explore & export"])
analytics = page in ["Executive overview","Credit risk analysis","Financial behaviour","Explore & export"]
if analytics:
    st.sidebar.divider()
    st.sidebar.subheader("Filters")
    if st.sidebar.button("Reset filters", use_container_width=True):
        for k in ["filter_score","filter_month","filter_occ","filter_age","filter_mix"]:
            st.session_state.pop(k, None)
        st.rerun()
    scores = st.sidebar.multiselect("Credit score", SCORES, default=SCORES, key="filter_score")
    months = sorted(df.Month.unique().tolist())
    selected_months = st.sidebar.multiselect("Month", months, default=months, key="filter_month",
                                              format_func=lambda x: f"Month {x:g}")
    occupations = sorted(df.Occupation.unique().tolist())
    selected_occ = st.sidebar.multiselect("Occupation", occupations, default=occupations, key="filter_occ")
    mixes = ["Bad","Standard","Good"]
    selected_mix = st.sidebar.multiselect("Credit mix", mixes, default=mixes, key="filter_mix")
    lo, hi = int(df.Age.min()), int(np.ceil(df.Age.max()))
    age = st.sidebar.slider("Age range", lo, hi, (lo,hi), key="filter_age") if lo < hi else (lo,hi)
    d = df[df.Credit_Score.isin(scores) & df.Month.isin(selected_months) &
           df.Occupation.isin(selected_occ) & df.Credit_Mix.isin(selected_mix) & df.Age.between(*age)]
    st.sidebar.caption(f"{len(d):,} of {len(df):,} records selected")
    if d.empty:
        st.warning("No records match these filters. Broaden or reset the selection.")
        st.stop()
else:
    st.sidebar.info("Model pages use the complete dataset, not dashboard filters.")

if page == "Executive overview":
    header("Credit score analytics", "Portfolio overview · Customer financial behaviour and creditworthiness")
    metric_row(d)
    a,b = st.columns([1,1.45])
    counts = d.Credit_Score.value_counts().reindex(SCORES, fill_value=0).rename_axis("Credit_Score").reset_index(name="Records")
    with a:
        fig = px.pie(counts, names="Credit_Score", values="Records", hole=.65,
                     color="Credit_Score", color_discrete_map=COLORS, title="Credit score composition")
        fig.update_traces(textposition="inside", textinfo="percent")
        fig.add_annotation(text=f"{len(d):,}<br>records", x=.5,y=.5, showarrow=False, font_size=15)
        chart(fig)
    with b:
        t = d.groupby(["Month","Credit_Score"]).size().reset_index(name="Records")
        t["Share"] = t.Records / t.groupby("Month").Records.transform("sum") * 100
        chart(px.line(t, x="Month", y="Share", color="Credit_Score", markers=True,
                       color_discrete_map=COLORS, title="Monthly credit score share (%)",
                       category_orders={"Credit_Score":SCORES}, labels=LABELS).update_xaxes(dtick=1))
    c,e = st.columns(2)
    with c:
        chart(mix_chart(d, "Credit_Mix","Credit score by credit mix"))
    with e:
        t = d.groupby("Credit_Score", observed=True).Outstanding_Debt.mean().reset_index()
        chart(score_bar(t,"Credit_Score","Outstanding_Debt","Average outstanding debt by score")
              .update_layout(showlegend=False))
    st.caption("Metrics summarize customer-month records unless explicitly labelled unique customers. Financial amounts use the dataset's original, unspecified currency unit.")

elif page == "Credit risk analysis":
    header("Credit risk analysis", "Explore associations between credit ratings, debt and repayment behaviour")
    metric_row(d)
    a,b = st.columns(2)
    with a:
        metric = st.selectbox("Financial indicator", ["Outstanding_Debt","Annual_Income","Interest_Rate",
                "Delay_from_due_date","Num_of_Delayed_Payment","Num_of_Loan","Credit_History_Age"], format_func=label)
        # Sample only the chart for responsiveness; summaries below use all records.
        sample = d.sample(min(len(d),15000),random_state=42)
        chart(px.box(sample, x="Credit_Score", y=metric, color="Credit_Score",
                     color_discrete_map=COLORS, category_orders={"Credit_Score":SCORES},
                     labels=LABELS, title=f"{label(metric)} distribution by score", points=False))
    with b:
        chart(mix_chart(d,"Payment_of_Min_Amount","Credit score by minimum payment status"))
    a,b = st.columns(2)
    with a:
        scatter = d.sample(min(len(d),5000),random_state=42)
        chart(px.scatter(scatter,x="Annual_Income",y="Outstanding_Debt",color="Credit_Score",
                 color_discrete_map=COLORS, labels=LABELS, opacity=.5, title="Income vs outstanding debt"))
    with b:
        chart(mix_chart(d,"Num_of_Loan","Score distribution by number of loans"))
    st.subheader("Financial profile by credit score")
    cols = ["Annual_Income","Outstanding_Debt","Interest_Rate","Delay_from_due_date","Num_of_Delayed_Payment"]
    st.dataframe(d.groupby("Credit_Score")[cols].median().reindex(SCORES).rename(columns=LABELS).round(2),
                 use_container_width=True)
    st.caption("Median values use all filtered records; box and scatter plots use reproducible samples. Credit score is not an observed loan default or fraud outcome.")

elif page == "Financial behaviour":
    header("Financial behaviour", "Income, spending, repayment and customer segmentation")
    a,b,c,dcol = st.columns(4)
    a.metric("Median annual income", f"{d.Annual_Income.median():,.0f}")
    b.metric("Avg. credit utilization", f"{d.Credit_Utilization_Ratio.mean():.1f}%")
    c.metric("Median monthly balance", f"{d.Monthly_Balance.median():,.0f}")
    dcol.metric("Median monthly EMI", f"{d.Total_EMI_per_month.median():,.0f}")
    a,b = st.columns(2)
    with a:
        chart(mix_chart(d,"Occupation","Credit score by occupation").update_layout(xaxis_tickangle=-35),420)
    with b:
        customer = d.sort_values("Month").drop_duplicates("Customer_ID")
        chart(px.histogram(customer, x="Age", nbins=20, color_discrete_sequence=PALETTE,
                  title="Age distribution · one record per customer", labels=LABELS),420)
    a,b = st.columns(2)
    with a:
        agg = d.groupby("Payment_Behaviour").size().sort_values().reset_index(name="Records")
        agg["Behaviour"] = agg.Payment_Behaviour.str.replace("_"," ")
        chart(px.bar(agg,x="Records",y="Behaviour",orientation="h",
                     color_discrete_sequence=["#337fa5"],title="Spending and payment patterns"),390)
    with b:
        nums = ["Annual_Income","Outstanding_Debt","Interest_Rate","Num_of_Loan",
                "Credit_Utilization_Ratio","Total_EMI_per_month","Monthly_Balance","Delay_from_due_date"]
        corr = d[nums].corr().rename(index=label,columns=label)
        chart(go.Figure(go.Heatmap(z=corr.values,x=corr.columns,y=corr.index,
                    zmin=-1,zmax=1,colorscale="RdBu",reversescale=True,
                    hovertemplate="%{x}<br>%{y}<br>r=%{z:.2f}<extra></extra>"))
              .update_layout(title="Financial indicator correlations"),430)

elif page == "Model performance":
    header("Machine learning performance", "Customer-grouped holdout evaluation and model explainability")
    try:
        model, features, test, pred, report, cm = train_tree(df)
    except ValueError as exc:
        st.error(f"Training unavailable: {exc}")
        st.stop()
    ytrue = df.iloc[test].Credit_Score.map(dict(zip(SCORES,range(3))))
    macro = report.loc["macro avg"]
    a,b,c,e = st.columns(4)
    a.metric("Test accuracy", f"{accuracy_score(ytrue,pred):.2%}")
    b.metric("Macro precision", f"{macro.precision:.2%}")
    c.metric("Macro recall", f"{macro.recall:.2%}")
    e.metric("Macro F1-score", f"{macro['f1-score']:.2%}")
    st.caption(f"Live Decision Tree evaluation · {len(test):,} test records · 80/20 customer-grouped split · depth 5, minimum leaf size 30.")
    comparison = pd.DataFrame({
      "Model":["Logistic Regression","Decision Tree","Random Forest"],
      "Accuracy":[65.52,71.05,68.02], "Macro precision":[63.88,68.61,66.75],
      "Macro recall":[69.28,69.46,72.57], "Macro F1":[64.85,68.99,67.54]})
    st.subheader("Notebook model comparison")
    st.caption("Recorded tuned-model results from the supplied notebook; this comparison does not change with uploaded data.")
    long = comparison.melt(id_vars="Model",var_name="Metric",value_name="Score (%)")
    chart(px.bar(long,x="Metric",y="Score (%)",color="Model",barmode="group",
                 color_discrete_sequence=PALETTE,text_auto=".1f").update_yaxes(range=[0,100]),390)
    a,b = st.columns(2)
    with a:
        norm = st.radio("Confusion matrix display",["Counts","Row percentages"],horizontal=True)
        z = cm if norm == "Counts" else np.divide(cm,cm.sum(axis=1,keepdims=True),
                out=np.zeros_like(cm,dtype=float),where=cm.sum(axis=1,keepdims=True)!=0)*100
        texts = [[str(int(v)) if norm=="Counts" else f"{v:.1f}%" for v in row] for row in z]
        fig = go.Figure(go.Heatmap(z=z,x=SCORES,y=SCORES,colorscale="Blues",text=texts,texttemplate="%{text}"))
        chart(fig.update_layout(title="Confusion matrix · live model",xaxis_title="Predicted",yaxis_title="Actual").update_yaxes(autorange="reversed"),360)
    with b:
        imp = pd.DataFrame({"Feature":[label(f) for f in features],"Importance":model.feature_importances_*100})
        imp = imp.nlargest(10,"Importance").sort_values("Importance")
        chart(px.bar(imp,x="Importance",y="Feature",orientation="h",title="Top feature importance (%)",
                 color_discrete_sequence=["#16a88b"]),390)
    st.dataframe(report.loc[SCORES,["precision","recall","f1-score","support"]].round(4),use_container_width=True)
    st.info("Feature importance describes predictive contribution, not causality. The notebook selected Decision Tree by macro F1; Random Forest achieved higher macro recall.")

elif page == "Credit score prediction":
    header("Credit score prediction", "Experiment with a financial profile using the tuned Decision Tree")
    st.caption("Educational simulation only. Model class probabilities are not calibrated default probabilities and must not be used for lending approval.")
    try:
        model, features, test, pred, report, cm = train_tree(df)
    except ValueError as exc:
        st.error(f"Training unavailable: {exc}")
        st.stop()
    example = st.selectbox("Starting profile",["Typical profile","Poor score example","Standard score example","Good score example"])
    subset = df if example=="Typical profile" else df[df.Credit_Score.eq(example.split()[0])]
    row = df.iloc[0] if subset.empty else subset.iloc[len(subset)//2]
    vals = {}
    with st.form("prediction_"+example):
        st.subheader("Financial profile")
        columns = st.columns(3)
        for i, col in enumerate(NUM_COLS):
            with columns[i%3]:
                mn, mx = float(df[col].min()), float(df[col].max())
                vals[col] = st.number_input(label(col), min_value=mn,max_value=mx,
                    value=float(row[col]),step=1.0 if col in ["Age","Num_Bank_Accounts","Num_Credit_Card",
                    "Num_of_Loan","Num_of_Delayed_Payment","Num_Credit_Inquiries","Delay_from_due_date","Credit_History_Age"] else .1,
                    format="%.2f")
        for i,col in enumerate(["Credit_Mix"]+CAT_COLS):
            with columns[i%3]:
                opts = sorted(df[col].unique().tolist())
                vals[col] = st.selectbox(label(col),opts,index=opts.index(row[col]),
                                         format_func=lambda x: x.replace("_"," "))
        submitted = st.form_submit_button("Predict credit score", type="primary",use_container_width=True)
    if submitted:
        xx = encode(pd.DataFrame([vals]),features)
        result = int(model.predict(xx)[0])
        probabilities = model.predict_proba(xx)[0]
        a,b = st.columns([1,2])
        with a:
            st.metric("Predicted credit score", SCORES[result])
            st.metric("Model probability", f"{probabilities[list(model.classes_).index(result)]:.1%}")
        with b:
            p = pd.DataFrame({"Credit_Score":[SCORES[int(i)] for i in model.classes_],"Probability":probabilities*100})
            chart(score_bar(p,"Credit_Score","Probability","Model class probabilities (%)")
                  .update_yaxes(range=[0,100]).update_layout(showlegend=False),300)
        st.caption("Probabilities reflect training samples in the selected decision-tree leaf, not a guarantee of actual creditworthiness.")

else:
    header("Explore and export", "Inspect filtered financial records without direct identifiers")
    safe = d.drop(columns=["Customer_ID"]).copy()
    st.metric("Matching records",f"{len(safe):,}")
    selected = st.multiselect("Columns to display", safe.columns.tolist(),
        default=["Month","Occupation","Credit_Score","Credit_Mix","Annual_Income","Outstanding_Debt","Interest_Rate"])
    if selected:
        st.dataframe(safe[selected].head(1000),use_container_width=True,hide_index=True)
        st.caption("Preview: first 1,000 filtered records. Export includes every filtered record in the selected columns.")
        st.download_button("Download filtered CSV",safe[selected].to_csv(index=False).encode(),
                           "credit_analytics_filtered.csv","text/csv",use_container_width=True)
    else:
        st.info("Select at least one column.")
    with st.expander("Dataset and methodology"):
        st.write("The supplied case-study CSV contains repeated monthly financial observations. Direct identifiers and customer IDs are excluded from exports. Customer ID is used internally to prevent train/test customer overlap.")
        st.write("The data does not include verified defaults or fraud labels. This dashboard is an educational credit-score classification project, not a live credit bureau or decision system.")

st.sidebar.divider()
st.sidebar.caption("Portfolio project • Academic demonstration")
