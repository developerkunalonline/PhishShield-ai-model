# train_phishing_model_fixed.py - Fixed CSV Parsing for Phishing Detection

import pandas as pd
import numpy as np
import joblib
import re
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from scipy.sparse import hstack
from feature_extractor import generate_features

def parse_csv_line(line):
    """Parse the malformed CSV line to extract the URL"""
    try:
        # The format is: "phish_id,http","//domain.com/path,http","//phishtank.com/...
        # We need to extract and combine the first two parts to form the complete URL
        
        # Remove the outer quotes
        line = line.strip().strip('"')
        
        # Split by '","' to get the parts
        parts = line.split('","')
        
        if len(parts) >= 2:
            # First part: "phish_id,http" or "phish_id,https"
            first_part = parts[0].strip('"')
            
            # Second part: "//domain.com/path,http"
            second_part = parts[1].strip('"')
            
            # Extract protocol from first part
            if ',https' in first_part:
                protocol = 'https:'
            elif ',http' in first_part:
                protocol = 'http:'
            else:
                return None
            
            # Extract the domain/path from second part (before the comma)
            if ',' in second_part:
                domain_path = second_part.split(',')[0]
            else:
                domain_path = second_part
            
            # Combine to form complete URL
            if domain_path.startswith('//'):
                complete_url = protocol + domain_path
                return complete_url.strip()
    
    except Exception as e:
        print(f"Error parsing line: {e}")
    
    return None

def load_phishing_urls():
    """Load and parse the phishing URLs from the CSV file"""
    phishing_urls = []
    
    try:
        with open('verified_online.csv', 'r', encoding='utf-8') as file:
            lines = file.readlines()[1:]  # Skip header
            
        print(f"Processing {len(lines)} lines from CSV...")
        
        for i, line in enumerate(lines[:10000]):  # Process first 10000 lines
            if i % 1000 == 0:
                print(f"Processed {i} lines, found {len(phishing_urls)} URLs so far...")
                
            url = parse_csv_line(line)
            if url and url.startswith(('http://', 'https://')) and url not in phishing_urls:
                # Basic validation - make sure it looks like a real URL
                if '.' in url and len(url) > 10:
                    phishing_urls.append(url)
                    
        print(f"Successfully loaded {len(phishing_urls)} unique phishing URLs")
        return phishing_urls[:3000]  # Limit for training
        
    except Exception as e:
        print(f"Error loading phishing URLs: {e}")
        return []

def get_legitimate_urls():
    """Generate a comprehensive set of legitimate URLs for training"""
    legitimate_urls = [
        # Major platforms
        'https://www.google.com',
        'https://www.youtube.com', 
        'https://www.facebook.com',
        'https://www.twitter.com',
        'https://www.instagram.com',
        'https://www.linkedin.com',
        'https://www.github.com',
        'https://www.stackoverflow.com',
        'https://www.reddit.com',
        'https://www.wikipedia.org',
        
        # E-commerce
        'https://www.amazon.com',
        'https://www.ebay.com',
        'https://www.etsy.com',
        'https://www.shopify.com',
        'https://www.walmart.com',
        'https://www.target.com',
        'https://www.aliexpress.com',
        
        # Tech companies
        'https://www.microsoft.com',
        'https://www.apple.com',
        'https://www.adobe.com',
        'https://www.salesforce.com',
        'https://www.oracle.com',
        'https://aws.amazon.com',
        'https://cloud.google.com',
        'https://azure.microsoft.com',
        
        # Financial services (legitimate)
        'https://www.paypal.com',
        'https://www.chase.com',
        'https://www.bankofamerica.com',
        'https://www.wellsfargo.com',
        'https://www.citibank.com',
        'https://www.visa.com',
        'https://www.mastercard.com',
        
        # Media and news
        'https://www.cnn.com',
        'https://www.bbc.com',
        'https://www.reuters.com',
        'https://www.bloomberg.com',
        'https://www.techcrunch.com',
        'https://www.theverge.com',
        'https://www.wired.com',
        
        # Entertainment
        'https://www.netflix.com',
        'https://www.spotify.com',
        'https://www.hulu.com',
        'https://www.twitch.tv',
        'https://www.discord.com',
        
        # Educational
        'https://www.coursera.org',
        'https://www.edx.org',
        'https://www.khanacademy.org',
        'https://www.mit.edu',
        'https://www.stanford.edu',
        'https://www.harvard.edu',
        
        # Government
        'https://www.usa.gov',
        'https://www.irs.gov',
        'https://www.cdc.gov',
        'https://www.fbi.gov',
        'https://www.whitehouse.gov',
        
        # Indian websites
        'https://www.flipkart.com',
        'https://www.myntra.com',
        'https://www.paytm.com',
        'https://www.zomato.com',
        'https://www.swiggy.com',
        'https://www.ola.com',
        'https://www.uber.com',
        'https://www.makemytrip.com',
        'https://www.redbus.in',
        'https://www.naukri.com',
        'https://www.sbi.co.in',
        'https://www.icicibank.com',
        'https://www.hdfcbank.com',
        'https://www.axisbank.com',
    ]
    
    # Generate variations
    extended_urls = []
    for url in legitimate_urls:
        extended_urls.append(url)
        
        # Add subdomain variations
        domain = url.replace('https://www.', '').replace('https://', '')
        base_domain = domain.split('/')[0]
        
        extended_urls.extend([
            f'https://support.{base_domain}',
            f'https://help.{base_domain}',
            f'https://blog.{base_domain}',
            f'https://api.{base_domain}',
            f'https://docs.{base_domain}',
            f'https://mail.{base_domain}',
            f'https://news.{base_domain}',
        ])
        
        # Add path variations
        extended_urls.extend([
            f'{url}/about',
            f'{url}/contact',
            f'{url}/help',
            f'{url}/support',
            f'{url}/login',
            f'{url}/register',
            f'{url}/products',
            f'{url}/services',
        ])
    
    return list(set(extended_urls))[:3000]  # Remove duplicates and limit

def prepare_training_data():
    """Prepare the training dataset with features"""
    print("Loading phishing URLs...")
    phishing_urls = load_phishing_urls()
    
    print("Loading legitimate URLs...")
    legitimate_urls = get_legitimate_urls()
    
    if len(phishing_urls) == 0:
        print("ERROR: No phishing URLs could be parsed from the CSV!")
        print("Please check the CSV format and parsing logic.")
        return None, None, None, None
    
    # Balance the dataset
    min_size = min(len(phishing_urls), len(legitimate_urls))
    phishing_urls = phishing_urls[:min_size]
    legitimate_urls = legitimate_urls[:min_size]
    
    print(f"Using {len(phishing_urls)} phishing URLs and {len(legitimate_urls)} legitimate URLs")
    
    # Create labels
    all_urls = phishing_urls + legitimate_urls
    labels = [1] * len(phishing_urls) + [0] * len(legitimate_urls)  # 1 = phishing, 0 = legitimate
    
    print("Extracting features...")
    # Extract rule-based features
    rule_features = []
    for i, url in enumerate(all_urls):
        if i % 500 == 0:
            print(f"Processing URL {i+1}/{len(all_urls)}")
        features = generate_features(url)
        rule_features.append(list(features.values()))
    
    # Convert to DataFrame
    feature_columns = list(generate_features("dummy").keys())
    rule_df = pd.DataFrame(rule_features, columns=feature_columns)
    
    return all_urls, rule_df, labels, feature_columns

def train_model():
    """Train the phishing detection model"""
    print("="*50)
    print("PHISHING DETECTION MODEL TRAINING")
    print("="*50)
    
    # Test CSV parsing first
    print("\nTesting CSV parsing...")
    test_lines = [
        '"9233810,http","//allegrolokalnie.6828386.shop,http","//www.phishtank.com/phish_detail.php?phish_id=9233810,2025-10-08T06",44,18.0000000,"00,yes,2025-10-08T06",52,22.0000000,"00,yes,Allegro"',
        '"9233808,https","//distrb-mrelay.com/,http","//www.phishtank.com/phish_detail.php?phish_id=9233808,2025-10-08T06",34,32.0000000,"00,yes,2025-10-08T07",2,57.0000000,"00,yes,Other"'
    ]
    
    for line in test_lines:
        parsed_url = parse_csv_line(line)
        print(f"Parsed URL: {parsed_url}")
    
    # Prepare data
    urls, rule_features, labels, feature_columns = prepare_training_data()
    
    if urls is None:
        return None
    
    print(f"\nDataset Summary:")
    print(f"Total URLs: {len(urls)}")
    print(f"Phishing URLs: {sum(labels)}")
    print(f"Legitimate URLs: {len(labels) - sum(labels)}")
    print(f"Features: {len(feature_columns)}")
    
    # Show some example URLs
    print(f"\nSample Phishing URLs:")
    phishing_samples = [url for i, url in enumerate(urls) if labels[i] == 1][:5]
    for url in phishing_samples:
        print(f"  {url}")
    
    # Create TF-IDF features
    print("\nCreating TF-IDF features...")
    tfidf_vectorizer = TfidfVectorizer(
        max_features=1000,
        ngram_range=(1, 3),
        analyzer='char',
        lowercase=True,
        min_df=1,
        max_df=0.95
    )
    
    tfidf_features = tfidf_vectorizer.fit_transform(urls)
    
    # Combine features
    print("Combining features...")
    X = hstack([rule_features.values, tfidf_features])
    y = np.array(labels)
    
    # Split data
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Train model
    print("\nTraining Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Make predictions
    print("Making predictions...")
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    print(f"\nConfusion Matrix:")
    print("                Predicted")
    print("                Legit  Phishing")
    print(f"Actual Legit    {conf_matrix[0][0]:5d}     {conf_matrix[0][1]:5d}")
    print(f"Actual Phishing {conf_matrix[1][0]:5d}     {conf_matrix[1][1]:5d}")
    
    # Calculate additional metrics
    tn, fp, fn, tp = conf_matrix.ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\nDetailed Metrics:")
    print(f"True Positives:  {tp}")
    print(f"True Negatives:  {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1_score:.4f}")
    
    # Classification report
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Phishing']))
    
    # Feature importance
    feature_importance = model.feature_importances_[:len(feature_columns)]
    print(f"\nTop Feature Importances:")
    for feature, importance in zip(feature_columns, feature_importance):
        print(f"{feature}: {importance:.4f}")
    
    # Save the model
    print(f"\nSaving model...")
    model_data = {
        'model': model,
        'tfidf_vectorizer': tfidf_vectorizer,
        'rule_based_features_cols': feature_columns,
        'accuracy': accuracy,
        'confusion_matrix': conf_matrix.tolist(),
        'feature_importance': dict(zip(feature_columns, feature_importance))
    }
    
    joblib.dump(model_data, 'advanced_phishing_model.pkl')
    print("Model saved as 'advanced_phishing_model.pkl'")
    
    # Test with some examples
    print(f"\n" + "="*50)
    print("TESTING WITH SAMPLE URLs")
    print("="*50)
    
    test_urls = [
        'https://www.google.com',
        'http://allegrolokalnie.6828386.shop',  # From your dataset
        'https://distrb-mrelay.com/',  # From your dataset  
        'https://www.github.com',
        'https://secure-paypal-verify.suspicious.com',
        'https://www.facebook.com'
    ]
    
    for url in test_urls:
        try:
            rule_features_test = pd.DataFrame([generate_features(url)], columns=feature_columns)
            tfidf_features_test = tfidf_vectorizer.transform([url])
            X_test_sample = hstack([rule_features_test.values, tfidf_features_test])
            
            prediction = model.predict(X_test_sample)[0]
            probability = model.predict_proba(X_test_sample)[0, 1] * 100
            
            status = "PHISHING" if prediction == 1 else "LEGITIMATE"
            print(f"{url[:60]:<60} | {status:<10} | {probability:.1f}%")
        except Exception as e:
            print(f"{url[:60]:<60} | ERROR: {e}")
    
    print("\n" + "="*50)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*50)
    
    return model_data

if __name__ == "__main__":
    train_model()