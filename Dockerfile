# 1. Use an official lightweight Python image as the base
FROM python:3.9-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy the requirements file first (to leverage Docker cache)
COPY requirements.txt .

# 4. Install the required Python packages
RUN pip install -r requirements.txt

# 5. Copy your Streamlit script, trained models, and labels into the container
COPY app.py .
COPY "classical_best.pt" .
COPY "aug_best.pt" .
COPY label_map.json .

# 6. Expose the port that Streamlit uses by default
EXPOSE 8501

# 7. Tell Docker how to run your Streamlit app
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
