"""Stage 6: a web page where anyone can try the churn model."""  # Docstring: says what this file does.
import os  # Reads settings from the computer, like the port number a hosting service gives us.

import gradio as gr  # Gradio builds a web page from Python, with no HTML needed.

from src.predict import CHOICES, FEATURES, NUMERIC_FEATURES, predict_customer  # Reuse the Stage 4 code and the allowed choices.

LABELS = {  # Friendlier names to show on the page, instead of raw column names.
    "tenure": "Months as a customer", "MonthlyCharges": "Monthly bill ($)", "TotalCharges": "Total paid so far ($)",  # Number columns.
    "gender": "Gender", "SeniorCitizen": "Senior citizen (65+)", "Partner": "Has a partner", "Dependents": "Has dependents",  # Personal details.
    "PhoneService": "Phone service", "MultipleLines": "Multiple phone lines", "InternetService": "Internet type",  # Phone and internet.
    "OnlineSecurity": "Online security add-on", "OnlineBackup": "Online backup add-on",  # Add-ons.
    "DeviceProtection": "Device protection add-on", "TechSupport": "Tech support add-on",  # More add-ons.
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies", "Contract": "Contract",  # Streaming and contract.
    "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method",  # Billing.
}  # Closes the dictionary.

DEFAULTS = {  # The values the form starts with: a typical high-risk new customer, so the first click shows something interesting.
    "tenure": 2, "MonthlyCharges": 85.0, "TotalCharges": 170.0, "gender": "Female", "SeniorCitizen": "No",  # Numbers and personal details.
    "Partner": "No", "Dependents": "No", "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",  # Household and services.
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",  # Add-ons.
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",  # Contract and billing.
}  # Closes the dictionary.


def run_prediction(*values) -> str:  # Gradio calls this with one value per input box, in the same order as FEATURES.
    customer = dict(zip(FEATURES, values))  # Pair each column name with its value: {"tenure": 2, ...}.
    customer["tenure"] = int(customer["tenure"])  # Sliders can send 2.0; the model expects a whole number of months.
    result = predict_customer(customer)  # Predict and explain with the Stage 4 function.

    lines = [f"## Risk: {result['risk_level']} ({result['risk_score']:.0%})"]  # Big heading, e.g. "Risk: High (89%)". ".0%" shows 0.889 as 89%.
    lines.append("**Main reasons the risk is higher:**")  # Sub-heading.
    for r in result["raises_risk"] or [{"feature": "None", "value": "-", "effect": 0}]:  # Each reason, or a placeholder if there are none.
        lines.append(f"- {LABELS.get(r['feature'], r['feature'])}: **{r['value']}**")  # e.g. "- Contract: **Month-to-month**".
    lines.append("\n**Main reasons the risk is lower:**")  # Sub-heading.
    for r in result["lowers_risk"] or [{"feature": "None", "value": "-", "effect": 0}]:  # Same for the protective reasons.
        lines.append(f"- {LABELS.get(r['feature'], r['feature'])}: **{r['value']}**")  # One line each.
    lines.append("\n_Risk score from a Random Forest trained on 5,634 telecom customers. A score is a ranking, not a guarantee._")  # Honest note in small italic text.
    return "\n".join(lines)  # Join everything into one block of Markdown text for the page.


GROUPS = {  # How the form is split into three columns on the page.
    "Account": ["tenure", "MonthlyCharges", "TotalCharges", "Contract", "PaperlessBilling", "PaymentMethod"],  # Money and contract.
    "Services": ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",  # Phone and internet...
                 "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"],  # ...and add-ons.
    "Personal": ["gender", "SeniorCitizen", "Partner", "Dependents"],  # About the person.
}  # Closes the dictionary.


def make_input(col: str):  # Creates the right kind of input box for one column.
    if col == "tenure":  # Months: a slider from 0 to 72.
        return gr.Slider(0, 72, value=DEFAULTS[col], step=1, label=LABELS[col])  # step=1 = whole months only.
    if col in NUMERIC_FEATURES:  # Money columns: a number box.
        return gr.Number(value=DEFAULTS[col], minimum=0, label=LABELS[col])  # minimum=0 blocks negative money.
    return gr.Dropdown(CHOICES[col], value=DEFAULTS[col], label=LABELS[col])  # Text columns: a drop-down with only the allowed choices, so no typos.


def build_page() -> gr.Blocks:  # Builds the whole web page.
    with gr.Blocks(title="Customer Churn Predictor") as page:  # A page made of blocks. Everything indented below goes on it.
        gr.Markdown("# Customer Churn Predictor\nFill in a customer's details to see how likely they are to leave, and why.")  # Title and intro.
        boxes = {}  # Will hold every input box, found by column name.
        with gr.Row():  # Put the three groups side by side.
            for group, cols in GROUPS.items():  # One column per group.
                with gr.Column():  # A vertical stack.
                    gr.Markdown(f"### {group}")  # Group heading.
                    for col in cols:  # Each field in this group.
                        boxes[col] = make_input(col)  # Make its box and remember it.
        button = gr.Button("Predict churn risk", variant="primary")  # The main button. "primary" makes it stand out.
        output = gr.Markdown()  # Empty at first; filled in when the button is clicked.
        inputs = [boxes[c] for c in FEATURES]  # Put the boxes in the exact order run_prediction expects.
        button.click(run_prediction, inputs=inputs, outputs=output)  # When clicked: send the 19 inputs to run_prediction and show its answer.
    return page  # Hand the finished page back.


if __name__ == "__main__":  # Only start the server when this file is run directly.
    build_page().launch(  # Start the web server.
        server_name="0.0.0.0",  # Listen on all network addresses, which hosting services need.
        server_port=int(os.environ.get("PORT", 7860)),  # Use the port the host gives us, or 7860 on your laptop.
        ssr_mode=False,  # Turn off server-side rendering, which needs Node.js and can crash on free hosting.
    )  # Closes the call.
