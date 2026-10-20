import cv2
import easyocr
import re
import numpy as np

def preprocess_strategies(image_path):
    """
    Generates multiple preprocessed variations of the image 
    to maximize the chances of OCR reading distorted letters.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image from {image_path}")

    # Convert to Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    strategies = []

    # 1. Standard Upscaled Grayscale (Preserves detail)
    resized_gray = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    strategies.append(("Upscaled Gray", resized_gray))

    # 2. Thresholding + Noise Removal (Otsu Binarization)
    blurred = cv2.GaussianBlur(resized_gray, (3, 3), 0)
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    strategies.append(("Otsu Binarization", otsu))

    # 3. Adaptive Thresholding (Great for uneven light/shadows)
    adaptive = cv2.adaptiveThreshold(
        resized_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    strategies.append(("Adaptive Threshold", adaptive))

    # 4. Morphological Cleaning (Erodes thin background noise/lines)
    kernel = np.ones((2, 2), np.uint8)
    eroded = cv2.erode(otsu, kernel, iterations=1)
    strategies.append(("Eroded Lines", eroded))

    return strategies

def solve_captcha(image_path):
    # Initialize EasyOCR Reader
    reader = easyocr.Reader(['en'], gpu=False)
    
    attempts = []

    try:
        image_variants = preprocess_strategies(image_path)
    except Exception as e:
        print(f"Error loading image: {e}")
        return None

    for name, processed_img in image_variants:
        # Run OCR without restricting character cases
        results = reader.readtext(
            processed_img, 
            detail=1  # Returns bounding box, text, and confidence
        )

        for bbox, text, confidence in results:
            # Clean string: KEEP both uppercase, lowercase, and numbers
            clean_text = re.sub(r'[^a-zA-Z0-9]', '', text)
            
            # Filter by typical CAPTCHA length (e.g., 4 to 8 characters)
            if 4 <= len(clean_text) <= 8:
                attempts.append({
                    "strategy": name,
                    "text": clean_text,
                    "confidence": confidence
                })

    if not attempts:
        print("Failed to read CAPTCHA across all strategies.")
        return None

    # Sort results by highest confidence score
    attempts.sort(key=lambda x: x['confidence'], reverse=True)
    best_result = attempts[0]

    print(f"--- CAPTCHA Solved ---")
    print(f"Text: {best_result['text']}")
    print(f"Confidence: {best_result['confidence']:.2%}")
    print(f"Winning Preprocessing Strategy: {best_result['strategy']}\n")

    return best_result['text']

if __name__ == "__main__":
    captcha_text = solve_captcha('captcha.jpg')
