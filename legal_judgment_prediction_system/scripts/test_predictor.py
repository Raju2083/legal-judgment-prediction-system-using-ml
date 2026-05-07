import sys
from pathlib import Path
import numpy as np

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.prediction import load_predictor
from src.logger import logger

def test():
    logger.info("Loading predictor...")
    predictor = load_predictor()
    
    texts = [
        "The defendant was caught red-handed with 10kg of drugs and confessed to the crime. There is DNA evidence linking them to the scene.",
        "The defendant was wrongly accused of theft. At the time of the incident, they were at a different city, as confirmed by several witnesses and bank records."
    ]
    
    for text in texts:
        print(f"\nTesting text: {text[:50]}...")
        result = predictor.predict(text)
        print(f"Predicted Label: {result['predicted_label']}")
        print(f"Confidence: {result['confidence']}")
        print(f"Probabilities: {result['probabilities']}")

if __name__ == "__main__":
    test()
