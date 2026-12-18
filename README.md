
# Handwritten Digit Recognition

## Project Overview
Handwritten Digit Recognition is a Deep Learning project that identifies handwritten digits from 0 to 9 using a Convolutional Neural Network (CNN).

The application provides an interactive Streamlit web interface where users can draw digits and receive predictions from the trained model.

## Features
- Draw handwritten digits using a canvas.
- Recognize digits from 0 to 9.
- Display prediction confidence.
- Detect blank and unclear drawings.
- Display a statistics graph showing class probabilities.
- Clear the canvas and make new predictions.

## Technologies Used
- Python
- TensorFlow and Keras
- Convolutional Neural Network (CNN)
- MNIST Dataset
- Streamlit
- NumPy
- Pillow
- Matplotlib

## Dataset
The model is trained using the MNIST dataset, which contains grayscale images of handwritten digits from 0 to 9.

Each image has dimensions of 28 × 28 pixels.

## Project Structure

```text
HandwrittenDigitRecognition/
│
├── app.py
├── handwritten_digit_model.keras
├── requirements.txt
├── README.md
└── screenshots/
```

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

Open the terminal in the project folder and execute:

```bash
streamlit run app.py
```

The application will open in your web browser.

## How to Use
1. Open the application.
2. Draw a digit between 0 and 9.
3. Click the Predict button.
4. View the predicted digit and confidence.
5. Check the Statistics Graph.
6. Click Clear to draw another digit.

## Limitations
- The model is designed specifically for handwritten digits from 0 to 9.
- Alphabet recognition is not supported.
- Unclear or unusual drawings may produce incorrect predictions.
- Confidence-based filtering cannot guarantee detection of every non-digit input.

## Future Enhancements
- Improve prediction accuracy.
- Add more robust non-digit detection.
- Support image uploads.
- Deploy the application online.

## Conclusion
This project demonstrates how Deep Learning and CNNs can be used to recognize handwritten digits through an interactive web application.
