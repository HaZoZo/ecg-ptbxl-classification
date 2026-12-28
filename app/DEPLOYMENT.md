# ECG Classification App — Deployment & Testing

## Live Application

[Open ECG PTB-XL Classification App](https://ecg-ptbxl-classification-eexnrsf6bwehkeykbuhbmp.streamlit.app/)

The application is deployed using Streamlit Community Cloud. It uses a deep learning model to classify 12-lead ECG signals and provides Grad-CAM visualizations to explain predictions.

## Testing Checklist

| Test | Description | Result |
|---|---|---|
| ECG Example 1 | Load an ECG from the test set and generate a prediction. | PASS |
| ECG Example 2 | Test a second ECG example. | PASS |
| ECG Example 3 | Test a third ECG example. | PASS |
| Grad-CAM Selector | Change the selected class and verify that the visualization updates. | PASS |
| CSV Download | Download the example ECG CSV from the application. | PASS |
| Valid CSV Upload | Upload the downloaded ECG CSV and generate a prediction. | PASS |
| Invalid File Upload | Attempt to upload an invalid TXT file. The application rejects it. | PASS |

## Sample Data

A valid ECG sample is provided in `app/sample_ecg.csv`.

The file contains 1000 rows and 12 ECG lead columns, with signal values expressed in millivolts.

## Testing Summary

All listed functional tests were successfully completed on the deployed application.

**Deployment URL:**  
https://ecg-ptbxl-classification-eexnrsf6bwehkeykbuhbmp.streamlit.app/