
import pickle

with open("models/sms_model.pkl", "rb") as f:
    model = pickle.load(f)

messages = [
    "Congratulations! You have won a free prize. Call now!",
    "Hi, are you coming to class today?",
    "URGENT! You have won a cash reward. Claim now."
]

predictions = model.predict(messages)

for message, prediction in zip(messages, predictions):
    print("\nMessage:", message)
    print("Prediction:", prediction)
