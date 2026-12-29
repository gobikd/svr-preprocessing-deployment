import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# ==================================================
# Medical Insurance Cost Prediction Application
# ==================================================


# Page configuration

st.set_page_config(
    page_title="Medical Insurance Cost Prediction",
    page_icon="📊",
    layout="wide"
)
# ==================================================
# Session State Initialisation
# ==================================================
if "submitted_raw_input" not in st.session_state:

    st.session_state["submitted_raw_input"] = None


if "submitted_encoded_input" not in st.session_state:

    st.session_state["submitted_encoded_input"] = None

if "prediction_results" not in st.session_state:
    st.session_state["prediction_results"] = None

if "submitted_inputs" not in st.session_state:
    st.session_state["submitted_inputs"] = None
    
# Application title

st.title("Medical Insurance Cost Prediction")

st.subheader("Support Vector Regression")

st.write(
    "Comparative deployment of Manual and Pipeline SVR models."
)

# Application status

st.success("Streamlit application launched successfully.")

# Application information

st.info(
    "Four trained SVR models have passed standalone deployment validation."
)

# ==================================================
# Section 2: User Input Parameters
# ==================================================

with st.sidebar:

    st.header("User Input Parameters")

    with st.form("prediction_form"):

        age = st.slider(
            "Age",
            min_value=18,
            max_value=64,
            value=35
        )

        sex = st.radio(
            "Sex",
            ["male", "female"],
            horizontal=True
        )

        bmi = st.number_input(
            "Body Mass Index (BMI)",
            min_value=10.0,
            max_value=60.0,
            value=27.5,
            step=0.1
        )

        children = st.slider(
            "Number of Children",
            min_value=0,
            max_value=5,
            value=2
        )

        smoker = st.radio(
            "Smoker",
            ["yes", "no"],
            horizontal=True
        )

        predict_button = st.form_submit_button(
            "Predict Insurance Cost",
            use_container_width=True
        )

# Display selected values


# ==================================================
# Section 3: Input DataFrame Preparation
# ==================================================

# Step 1: Create raw input DataFrame

raw_input = pd.DataFrame({
    "age": [age],
    "sex": [sex],
    "bmi": [bmi],
    "children": [children],
    "smoker": [smoker]
})

# Step 2: Manual categorical encoding

sex_male = 1 if sex == "male" else 0

smoker_yes = 1 if smoker == "yes" else 0

# Step 3: Create encoded input DataFrame

encoded_input = pd.DataFrame({
    "age": [age],
    "bmi": [bmi],
    "children": [children],
    "sex_male": [sex_male],
    "smoker_yes": [smoker_yes]
})



# ==================================================
# Section 4: Prediction Execution Control
# ==================================================

# Section 5: Model Restoration and Caching
# ==================================================


model_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "Saved_Models"
)

# Step 2: Define cached model-loading function

@st.cache_resource
def load_model(filename):

    with open(
        os.path.join(model_path, filename),
        "rb"
    ) as file:

        return pickle.load(file)


# Step 3: Restore Manual SVR Scenario A

loaded_model = load_model("SVR_Manual_A.pkl")

loaded_sc = load_model("X_Scaler_A.pkl")

loaded_scy = load_model("Y_Scaler_A.pkl")

feature_columns = load_model("Feature_Columns_A.pkl")


# Step 4: Restore Manual SVR Scenario B

loaded_model_B = load_model("SVR_Manual_B.pkl")

loaded_sc_B = load_model("X_Scaler_B.pkl")

feature_columns_B = load_model("Feature_Columns_B.pkl")


# Step 5: Restore Pipeline SVR Scenario A

loaded_pipeline_A = load_model("SVR_Pipeline_A.pkl")


# Step 6: Restore Pipeline SVR Scenario B

loaded_pipeline_B = load_model("SVR_Pipeline_B.pkl")


# Step 7: Verify restored models

model_status = pd.DataFrame({
    "Model": [
        "Manual SVR A",
        "Manual SVR B",
        "Pipeline SVR A",
        "Pipeline SVR B"
    ],
    "Restored Object": [
        type(loaded_model).__name__,
        type(loaded_model_B).__name__,
        type(loaded_pipeline_A).__name__,
        type(loaded_pipeline_B).__name__
    ],
    "Status": [
        "Restored",
        "Restored",
        "Restored",
        "Restored"
    ]
})
# ==================================================
# Section 5A: Consolidated Prediction Execution
# ==================================================

if predict_button:

    # Manual SVR Scenario A - X and Y scaled

    input_A = encoded_input[feature_columns]

    input_scaled_A = loaded_sc.transform(input_A)

    prediction_scaled_A = loaded_model.predict(
        input_scaled_A
    )

    prediction_manual_A = loaded_scy.inverse_transform(
        prediction_scaled_A.reshape(-1, 1)
    ).item()

    # Manual SVR Scenario B - X scaled only

    input_B = encoded_input[feature_columns_B]

    input_scaled_B = loaded_sc_B.transform(input_B)

    prediction_manual_B = loaded_model_B.predict(
        input_scaled_B
    ).item()

    # Pipeline SVR Scenario A

    prediction_pipeline_A = loaded_pipeline_A.predict(
        raw_input
    ).item()

    # Pipeline SVR Scenario B

    prediction_pipeline_B = loaded_pipeline_B.predict(
        raw_input
    ).item()

    # Store successfully processed input parameters

    st.session_state["submitted_inputs"] = {
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker
    }

    # Store all four prediction results

    st.session_state["prediction_results"] = {
        "manual_A": prediction_manual_A,
        "manual_B": prediction_manual_B,
        "pipeline_A": prediction_pipeline_A,
        "pipeline_B": prediction_pipeline_B
    }
    # Store preprocessing DataFrames
    st.session_state["submitted_raw_input"] = raw_input.copy()
    st.session_state["submitted_encoded_input"] = encoded_input.copy()
# ==================================================
# Prediction Status Messaging
# ==================================================

if predict_button:

    st.success(
        "New predictions generated successfully."
    )

elif st.session_state["prediction_results"] is not None:

    st.info(
        "Displaying the last submitted prediction results. "
        "Submit the sidebar input parameters to generate new predictions."
    )

else:

    st.info(
        "Configure the input parameters in the sidebar "
        "and click Predict Insurance Cost to begin."
    )
    
# ==================================================
# Section 5B: Last Submitted Input Parameters
# ==================================================

st.divider()

st.header("Last Submitted Input Parameters")

if st.session_state["submitted_inputs"] is not None:

    # Step 1: Retrieve stored input parameters

    submitted = st.session_state["submitted_inputs"]


    # Step 2: Create five horizontal columns

    input_col1, input_col2, input_col3, input_col4, input_col5 = st.columns(5)


    # Step 3: Display submitted input parameters

    with input_col1:

        st.metric(
            "Age",
            submitted["age"]
        )

    with input_col2:

        st.metric(
            "Sex",
            submitted["sex"].capitalize()
        )

    with input_col3:

        st.metric(
            "BMI",
            f"{submitted['bmi']:.1f}"
        )

    with input_col4:

        st.metric(
            "Children",
            submitted["children"]
        )

    with input_col5:

        st.metric(
            "Smoker",
            submitted["smoker"].capitalize()
        )

else:

    st.info(
        "No input parameters have been submitted yet."
    )
    
# ==================================================
# Sections 6 and 7: Comparative Prediction Dashboard
# ==================================================


if st.session_state["prediction_results"] is not None:

    # Step 1: Retrieve stored prediction results

    results = st.session_state["prediction_results"]

    prediction_manual_A = results["manual_A"]

    prediction_pipeline_A = results["pipeline_A"]

    prediction_manual_B = results["manual_B"]

    prediction_pipeline_B = results["pipeline_B"]


    # Step 2: Create main scenario columns

    scenario_A, scenario_B = st.columns(2)


    # Step 3: Scenario A - X and Y scaled

    with scenario_A:

        with st.container(border=True):

            st.subheader("Scenario A")

            st.caption("X and Y scaled")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Manual SVR",
                    f"{prediction_manual_A:,.2f}"
                )

            with col2:

                st.metric(
                    "Pipeline SVR",
                    f"{prediction_pipeline_A:,.2f}"
                )


    # Step 4: Scenario B - X scaled only

    with scenario_B:

        with st.container(border=True):

            st.subheader("Scenario B")

            st.caption("X scaled only")

            col3, col4 = st.columns(2)

            with col3:

                st.metric(
                    "Manual SVR",
                    f"{prediction_manual_B:,.2f}"
                )

            with col4:

                st.metric(
                    "Pipeline SVR",
                    f"{prediction_pipeline_B:,.2f}"
                )

else:

    st.info(
        "Submit input parameters to generate predictions."
    )

# ==================================================
# Section 8: Prediction Equivalence Verification
# ==================================================

st.divider()

st.header("Prediction Equivalence Verification")

if st.session_state["prediction_results"] is not None:

    # Step 1: Retrieve stored prediction results

    results = st.session_state["prediction_results"]

    prediction_manual_A = results["manual_A"]

    prediction_manual_B = results["manual_B"]

    prediction_pipeline_A = results["pipeline_A"]

    prediction_pipeline_B = results["pipeline_B"]

    # Step 2: Calculate absolute differences

    difference_A = abs(
        prediction_manual_A - prediction_pipeline_A
    )

    difference_B = abs(
        prediction_manual_B - prediction_pipeline_B
    )

    # Step 3: Verify numerical equivalence

    equivalent_A = np.isclose(
        prediction_manual_A,
        prediction_pipeline_A,
        rtol=0,
        atol=1e-8
    )

    equivalent_B = np.isclose(
        prediction_manual_B,
        prediction_pipeline_B,
        rtol=0,
        atol=1e-8
    )

    # Step 4: Create comparison DataFrame

    comparison = pd.DataFrame({
        "Scenario": ["A", "B"],
        "Manual SVR": [
            prediction_manual_A,
            prediction_manual_B
        ],
        "Pipeline SVR": [
            prediction_pipeline_A,
            prediction_pipeline_B
        ],
        "Absolute Difference": [
            difference_A,
            difference_B
        ],
        "Equivalent": [
            equivalent_A,
            equivalent_B
        ]
    })

    # Step 5: Display comparison results

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Absolute Difference":
                st.column_config.NumberColumn(
                    format="%.6e"
                )
        }
    )

    # Step 6: Overall validation

    if equivalent_A and equivalent_B:

        st.success(
            "Overall validation passed. "
            "Manual and Pipeline predictions are equivalent."
        )

    else:

        st.error(
            "Validation failed. "
            "Prediction differences exceed tolerance."
        )

else:

    st.info(
        "Submit input parameters to verify equivalence."
    )


# ==================================================
# Section 9: Technical Diagnostics
# ==================================================

st.divider()

st.header("Technical Diagnostics")


# Step 1: Input DataFrame and preprocessing details

with st.expander(
    "Input DataFrame and Preprocessing Details",
    expanded=False
):

    if st.session_state["submitted_raw_input"] is not None and \
       st.session_state["submitted_encoded_input"] is not None:

        raw_col, encoded_col = st.columns(2)

        with raw_col:

            st.subheader("Raw Input - Pipeline SVR")

            st.caption("Last submitted input before categorical encoding")

            st.dataframe(
                st.session_state["submitted_raw_input"],
                use_container_width=True,
                hide_index=True
            )

        with encoded_col:

            st.subheader("Encoded Input - Manual SVR")

            st.caption("Last submitted input after categorical encoding")

            st.dataframe(
                st.session_state["submitted_encoded_input"],
                use_container_width=True,
                hide_index=True
            )

    else:

        st.info(
            "Submit input parameters to display preprocessing details."
        )



# Step 2: Model restoration and caching details

with st.expander(
    "Model Restoration and Caching Details",
    expanded=False
):

    st.success(
        "All four SVR models restored successfully."
    )

    st.dataframe(
        model_status,
        use_container_width=True,
        hide_index=True
    )


# Step 3: Session state verification

with st.expander(
    "Session State Verification",
    expanded=False
):

    st.write("Stored Input Parameters")

    st.write(st.session_state["submitted_inputs"])

    st.write("Stored Prediction Results")

    st.write(st.session_state["prediction_results"])