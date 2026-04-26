from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle
import warnings

warnings.filterwarnings("ignore")

d = load_digits()
x = d.data
y = d.target

train_x, test_x, train_y, test_y = train_test_split(x, y, test_size=0.2)

model = LogisticRegression()
model.fit(train_x, train_y)

# SAVE MODEL
pickle.dump(model, open("digit_model.pkl", "wb"))

print("Model saved successfully!")