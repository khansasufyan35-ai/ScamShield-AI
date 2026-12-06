# ==========================================
# SCAMSHIELD AI - OOP PREDICTION SYSTEM
# ==========================================

import joblib
import pandas as pd
from pathlib import Path
from urllib.parse import urlparse
import re


class ScamShieldPredictor:

    def __init__(self):

        base_dir = Path(__file__).resolve().parent

        self.model = joblib.load(
            base_dir / "models" / "scamshield_model.pkl"
        )

        self.feature_names = joblib.load(
            base_dir / "models" / "feature_names.pkl"
        )

    def extract_features(self, url):

        if not re.match(r"^https?://", url, re.I):
            url = "https://" + url

        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        path = parsed.path

        features = {
            "having_IP_Address": -1,
            "URL_Length": -1 if len(url) >= 75 else (
                0 if len(url) >= 54 else 1
            ),
            "Shortining_Service": -1,
            "having_At_Symbol": -1 if "@" in url else 1,
            "double_slash_redirecting": -1 if "//" in path else 1,
            "Prefix_Suffix": -1 if "-" in domain else 1,
            "having_Sub_Domain": -1,
            "SSLfinal_State": 0,
            "Domain_registeration_length": 0,
            "Favicon": 0,
            "port": 1,
            "HTTPS_token": -1 if "https" in domain else 1,
            "Request_URL": 0,
            "URL_of_Anchor": 0,
            "Links_in_tags": 0,
            "SFH": 0,
            "Submitting_to_email": -1 if "mailto:" in url else 1,
            "Abnormal_URL": 0,
            "Redirect": 0,
            "on_mouseover": 0,
            "RightClick": 0,
            "popUpWidnow": 0,
            "Iframe": 0,
            "age_of_domain": 0,
            "DNSRecord": 0,
            "web_traffic": 0,
            "Page_Rank": 0,
            "Google_Index": 0,
            "Links_pointing_to_page": 0,
            "Statistical_report": 0
        }

        return pd.DataFrame(
            [[features[col] for col in self.feature_names]],
            columns=self.feature_names
        )

    def predict_website(self, url):

        data = self.extract_features(url)

        prediction = self.model.predict(data)[0]

        if prediction == -1:
            result = "PHISHING WEBSITE"
        else:
            result = "LEGITIMATE WEBSITE"

        return result


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    scanner = ScamShieldPredictor()

    print("\n================================")
    print("       SCAMSHIELD AI")
    print("================================")

    website = input("\nEnter Website URL: ")

    result = scanner.predict_website(website)

    print("\nWebsite Analysis Result:")
    print(result)

    print("\n================================")