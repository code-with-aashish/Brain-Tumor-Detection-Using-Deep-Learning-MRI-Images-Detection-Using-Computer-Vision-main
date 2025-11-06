from flask import Flask, render_template, request, send_from_directory
from tensorflow.keras.models import load_model
from keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os

# Initialize Flask app
app = Flask(__name__)

# Load the trained model
model = load_model("MRI/fixed_model.h5")


# Class labels
class_labels = ['pituitary', 'glioma', 'notumor', 'meningioma']

# Define the uploads folder
UPLOAD_FOLDER = './uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Helper function to predict tumor type
def predict_tumor(image_path):
    try:
        IMAGE_SIZE = 128
        img = load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
        img_array = img_to_array(img) / 255.0  # Normalize pixel values
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

        predictions = model.predict(img_array)
        predicted_class_index = np.argmax(predictions, axis=1)[0]
        confidence_score = np.max(predictions, axis=1)[0]

        if class_labels[predicted_class_index] == 'notumor':
            return "No Tumor", confidence_score
        else:
            return f"Tumor: {class_labels[predicted_class_index]}", confidence_score
    except Exception as e:
        raise ValueError(f"Error processing image: {str(e)}")

# Route for the main page (index.html)
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        try:
            # Handle file upload
            file = request.files.get('file')
            if not file or file.filename == '':
                return render_template('index.html', result=None, error="No file selected. Please choose an image file.")

            # Validate file type
            allowed_extensions = {'png', 'jpg', 'jpeg', 'dcm'}
            if '.' not in file.filename or file.filename.rsplit('.', 1)[1].lower() not in allowed_extensions:
                return render_template('index.html', result=None, error="Invalid file type. Please upload a PNG, JPG, JPEG, or DICOM file.")

            # Validate file size (10MB limit)
            file.seek(0, os.SEEK_END)
            file_size = file.tell()
            file.seek(0)
            if file_size > 10 * 1024 * 1024:
                return render_template('index.html', result=None, error="File size too large. Maximum allowed size is 10MB.")

            # Save the file
            file_location = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_location)

            # Predict the tumor
            result, confidence = predict_tumor(file_location)

            # Return result along with image path for display
            return render_template('index.html', result=result, confidence=f"{confidence*100:.2f}%", file_path=f'/uploads/{file.filename}')

        except ValueError as e:
            return render_template('index.html', result=None, error=str(e))
        except Exception as e:
            return render_template('index.html', result=None, error="An unexpected error occurred. Please try again.")

    return render_template('index.html', result=None)

# Route to serve uploaded files
@app.route('/uploads/<filename>')
def get_uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# Route for Brain Tumor Screening page
@app.route('/brain_tumor_screening')
def brain_tumor_screening():
    return render_template('Brain tumar Screening.html')

# Route for Sign Up page
@app.route('/sign_up')
def sign_up():
    return render_template('login/sign up.html')

# Route for Search Medicine page
@app.route('/search_medicine')
def search_medicine():
    return render_template('login/Search Medicine.html')

# Route for Full Body Checkups page
@app.route('/full_body_checkups')
def full_body_checkups():
    return render_template('login/Full Body Checkups.html')

# Route for Payment Gateway page
@app.route('/payment_gateway')
def payment_gateway():
    return render_template('login/payment gateway.html')

if __name__ == '__main__':
    app.run(debug=True)
