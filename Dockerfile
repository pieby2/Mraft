# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies (required for some ML libraries like LightGBM/SciPy)
RUN apt-get update && apt-get install -y \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file into the container
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire project into the container
COPY . .

# Create runtime directories for cached data, models, and results
RUN mkdir -p saved_data saved_models results

# Hugging Face Spaces require the app to run on port 7860
ENV PORT=7860
EXPOSE 7860

# Make sure permissions are correct for Hugging Face
RUN chmod -R 777 /app

# Command to run the FastAPI server
CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "7860"]
