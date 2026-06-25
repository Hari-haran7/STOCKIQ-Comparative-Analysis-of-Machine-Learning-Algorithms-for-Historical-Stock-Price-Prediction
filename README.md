# STOCKIO — Stock Price Prediction

STOCKIO is a machine learning-based web application that predicts stock prices using historical stock market data. The project uses multiple machine learning algorithms to analyze past trends and generate stock price predictions through an interactive Streamlit dashboard.

## Features

- Historical stock price analysis
- Machine learning based prediction
- Interactive web interface using Streamlit
- Data visualization using charts and graphs
- Comparative analysis of prediction models

## Supported Stocks

The application currently supports prediction for:

- HDFC Bank
- Infosys
- ITC
- Reliance Industries
- Tata Consultancy Services (TCS)

## Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Project Structure

```bash
STOCKIO-Stock-Price-Prediction/
│
├── app.py
├── ml_model.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── HDFCBANK.csv
│   ├── INFOSYS.csv
│   ├── ITC.csv
│   ├── RELIANCE.csv
│   └── TCS.csv
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/STOCKIO-Stock-Price-Prediction.git
```

Move into project directory:

```bash
cd STOCKIO-Stock-Price-Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Run the Streamlit app:

```bash
python -m streamlit run app.py
```

The application will run locally at:

```text
http://localhost:8501
```

## Machine Learning Workflow

1. Load stock market datasets  
2. Preprocess historical data  
3. Train machine learning models  
4. Compare algorithm performance  
5. Predict future stock prices  
6. Visualize results  

## Future Improvements

- Live stock market API integration
- Deep learning models (LSTM)
- Improved prediction accuracy
- Portfolio recommendation system

## Author

Harihara Balan S | Yogeshwar P | Praveen Balaji GS

## License

This project is intended for academic and educational purposes.