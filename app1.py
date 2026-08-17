print("FILE STARTED")
from sklearn import svm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier, StackingClassifier
#from sklearn.svm import SVC
from flask import Flask, render_template, request, redirect, session
import mysql.connector
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

app = Flask(__name__)
app.secret_key = "cancer_ai_secret"

# ---------------- DATABASE ----------------

print("Connecting to MySQL...")

"""try:
    db = mysql.connector.connect(
        host="localhost",
        user="root",
        password="root123",
        database="cancer_ai"
    )
    print("MySQL Connected!")

except Exception as e:
    print("MySQL Connection Error:", e)

cursor = db.cursor()"""


try:
    db = mysql.connector.connect(
        host="localhost",
        user="root",
        password="root123",
        port=3306,
        database="cancer_ai",
        use_pure=True
    )
    print("MySQL Connected")

    cursor = db.cursor()
    print("Checkpoint 2")

except Exception as e:
    print("MySQL Error:", e)
    db = None
    cursor = None

def executionquery(query,values):
    cursor.execute(query,values)
    db.commit()
    return

def retrivequery1(query,values):
    cursor.execute(query,values)
    data = cursor.fetchall()
    return data

def retrivequery2(query):
    cursor.execute(query)
    data = cursor.fetchall()
    return data


# ---------------- LOAD DATASET ----------------
print("Loading dataset...")
df = pd.read_csv("cervical-cancer_csv.csv")
print("Dataset loaded")

df.fillna(df.median(), inplace=True)

# -------- FEATURE SELECTION --------

selected_features = [
    "Age",
    "Number of sexual partners",
    "First sexual intercourse",
    "Num of pregnancies",
    "Smokes",
    "Hormonal Contraceptives",
    "IUD",
    "STDs"
]

X = df[selected_features]
y = df["Biopsy"]

#X = df.drop("Biopsy", axis=1)
#y = df["Biopsy"]

x_train,x_test,y_train,y_test = train_test_split(X,y,test_size=0.2)

# ---------------- TRAIN MODELS ----------------
"""
models = {
    "RandomForest": RandomForestClassifier(),
    "AdaBoost": AdaBoostClassifier(),
    "DecisionTree": DecisionTreeClassifier(),
    "LogisticRegression": LogisticRegression(),
    "XGBoost": xgb.XGBClassifier(),

    # NEW MODELS
    "KNN": KNeighborsClassifier(),
    "GradientBoosting": GradientBoostingClassifier(),

    "SVM": SVC(probability=True),   # IMPORTANT

    "Stacking": StackingClassifier(
        estimators=[
            ('rf', RandomForestClassifier()),
            ('adb', AdaBoostClassifier())
        ],
        final_estimator=LogisticRegression()
    )
}
"""
models = {
    "RandomForest": RandomForestClassifier(n_estimators=50),
    "AdaBoost": AdaBoostClassifier(n_estimators=50),
    "DecisionTree": DecisionTreeClassifier(),
    "LogisticRegression": LogisticRegression(max_iter=200),

    "XGBoost": xgb.XGBClassifier(n_estimators=50, verbosity=0),

    "KNN": KNeighborsClassifier(n_neighbors=5),

    "GradientBoosting": GradientBoostingClassifier(n_estimators=50),

    "SVM": svm,

    "Stacking": StackingClassifier(
        estimators=[
            ('rf', RandomForestClassifier(n_estimators=10)),
            ('adb', AdaBoostClassifier(n_estimators=10))
        ],
        final_estimator=LogisticRegression()
    )
}
print("Available models:", models.keys()) 
print("Training models...")

"""for m in models:
    print("Training", m)
    models[m].fit(x_train,y_train)"""

for m in models:
    print("Training", m)
    try:
        models[m].fit(x_train, y_train)
    except Exception as e:
        print(f"Error training {m}:", e)

print("Training complete")
# ---------------- ROUTES ----------------

@app.route("/")
def home():
    return render_template("index1.html")

@app.route("/about")
def about():
    return render_template("about1.html")

# ---------------- REGISTER ----------------

@app.route("/register",methods=["GET","POST"])
def register():

    if request.method=="POST":

        name=request.form["name"]
        email=request.form["email"]
        password=request.form["password"]

        query="INSERT INTO users(name,email,password) VALUES(%s,%s,%s)"
        cursor.execute(query,(name,email,password))
        db.commit()

        return redirect("/login")

    return render_template("register1.html")

# ---------------- LOGIN ----------------

@app.route("/login",methods=["GET","POST"])
def login():

    if request.method=="POST":

        email=request.form["email"]
        password=request.form["password"]

        query="SELECT * FROM users WHERE email=%s AND password=%s"
        cursor.execute(query,(email,password))

        user=cursor.fetchone()

        if user:
            session["user"]=email
            return redirect("/home2")

    return render_template("login1.html")


# ---------------- HOME PAGE ----------------

@app.route("/home2")
def home2():
    if "user" not in session:
        return redirect("/login")
    return render_template("home2.html")

# ---------------- DASHBOARD ----------------

@app.route("/dashboard")
def dashboard():

    if "user" not in session:
        return redirect("/login")

    email=session["user"]

    #cursor.execute("SELECT * FROM predictions WHERE email=%s",(email,))
    cursor.execute("""SELECT algorithm,risk,result,created_at FROM predictions WHERE email=%s ORDER BY created_at DESC""",(email,))
    history=cursor.fetchall()

    return render_template("dashboard.html",
                           history=history,
                           features=X.columns)

# ---------------- PREDICTION PAGE ----------------

@app.route("/prediction")
def prediction():
    if "user" not in session:
        return redirect("/login")

    return render_template("prediction.html", features=X.columns)

# ---------------- PREDICTION ----------------
@app.route("/predict",methods=["POST"])
def predict():

    if "user" not in session:
        return redirect("/login")

    algorithm=request.form["algorithm"]
    print("Selected Algorithm:", algorithm)
    print("Available Models:", list(models.keys()))

    if algorithm not in models:
        return f"Error: Model '{algorithm}' not found"
    data=[]

    for col in X.columns:
        data.append(float(request.form[col]))

    input_data = np.array(data).reshape(1, -1).astype(float)

    model = models[algorithm]

    # UNIVERSAL SAFE PREDICTION
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_data)
        probability = float(proba[0][1])
    else:
        pred = model.predict(input_data)[0]
        probability = float(pred)

    risk = float(round(probability * 100, 2))
    risk = float(risk)   # extra safety

    if risk>50:
        result="High Risk"
        doctor="⚠ Please consult a doctor immediately."
    else:
        result="Low Risk"
        doctor="✔ Risk is low but regular screening is recommended."

    cursor.execute(
    "INSERT INTO predictions(email,algorithm,risk,result) VALUES(%s,%s,%s,%s)",
    (str(session["user"]), str(algorithm), float(risk), str(result))
)
    db.commit()

    return render_template("prediction.html",
                           risk=risk,
                           result=result,
                           doctor=doctor,
                           features=X.columns)
# ---------------- HISTORY ----------------

@app.route("/history")
def history():
    if "user" not in session:
        return redirect("/login")

    cursor.execute("""
    SELECT algorithm,risk,result,created_at 
    FROM predictions 
    WHERE email=%s 
    ORDER BY created_at DESC
    """,(session["user"],))

    data = cursor.fetchall()

    return render_template("history.html", history=data)

# ---------------- LOGOUT ----------------

@app.route("/logout")
def logout():
    session.pop("user",None)
    return redirect("/")

# ---------------- RUN SERVER ----------------
print("Starting Flask server now...")

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)