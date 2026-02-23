from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import sqlite3
import os
import uuid
from ultralytics import YOLO

app = Flask(__name__)
app.secret_key = "secretkey123"

# ---------------- YOLO SETUP ----------------
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = YOLO("best.pt")  # make sure best.pt is in project root

ALLOWED_CLASSES = [
    "apple", "banana", "blue berry", "bread", "brinjal", "butter",
    "cabbage", "capsicum", "carrot", "cheese", "chicken",
    "chocolate", "corn", "cucumber", "egg", "flour",
    "fresh cream", "ginger", "green beans", "green chilly",
    "green leaves", "lemon", "meat", "milk", "mushroom",
    "potato", "shrimp"
]

# ---------------- DATABASE ----------------
def get_db():
    conn = sqlite3.connect("users.db")
    conn.row_factory = sqlite3.Row
    return conn

def create_table():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            email TEXT,
            mobile TEXT,
            diabetes TEXT,
            allergies TEXT,
            other_allergies TEXT
        )
    """)
    conn.commit()
    conn.close()

create_table()

# ---------------- RECIPE GENERATOR ----------------
def generate_recipe(detected_items):
    if not detected_items:
        return {
            "title": "No Vegetables Detected",
            "ingredients": [],
            "steps": ["Please upload a clearer image."]
        }

    title = "Special " + " & ".join(detected_items).title() + " Dish"

    ingredients = detected_items + [
        "salt",
        "pepper",
        "oil",
        "turmeric",
        "chili powder"
    ]

    steps = [
        f"Wash and chop {', '.join(detected_items)}.",
        "Heat oil in a pan.",
        f"Add {', '.join(detected_items)} and sauté for 5 minutes.",
        "Add salt, turmeric, chili powder and mix well.",
        "Cook for 10-15 minutes.",
        "Serve hot and enjoy."
    ]

    return {
        "title": title,
        "ingredients": ingredients,
        "steps": steps
    }

# ---------------- ROUTES ----------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        email = request.form.get("email")
        mobile = request.form.get("mobile")
        diabetes = request.form.get("diabetes")
        allergies = request.form.get("allergies")
        other_allergies = request.form.get("other_allergies")

        if not username or not password:
            return "❌ Username and password required"

        try:
            conn = get_db()
            conn.execute(
                """INSERT INTO users 
                (username, password, email, mobile, diabetes, allergies, other_allergies)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (username, password, email, mobile, diabetes, allergies, other_allergies)
            )
            conn.commit()
            conn.close()
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            return "❌ Username already exists"

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        conn = get_db()
        user = conn.execute(
            "SELECT * FROM users WHERE username=? AND password=?",
            (username, password)
        ).fetchone()
        conn.close()

        if user:
            session["user"] = user["username"]
            return redirect(url_for("home"))
        else:
            return "❌ Invalid Login"

    return render_template("login.html")


@app.route("/home")
def home():
    if "user" not in session:
        return redirect(url_for("login"))

    conn = get_db()
    user = conn.execute(
        "SELECT * FROM users WHERE username=?",
        (session["user"],)
    ).fetchone()
    conn.close()

    return render_template("home.html", user=user)


# ---------------- YOLO DETECTION ROUTE ----------------
@app.route("/detect", methods=["POST"])
def detect():
    if "user" not in session:
        return jsonify({"error": "Unauthorized"})

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"})

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No selected file"})

    filename = str(uuid.uuid4()) + ".jpg"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    results = model(filepath)

    detected_items = set()

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            if class_name in ALLOWED_CLASSES:
                detected_items.add(class_name)

    detected_list = list(detected_items)

    recipe = generate_recipe(detected_list)

    return jsonify({
        "detected": detected_list,
        "recipe": recipe,
        "image_path": "/" + filepath
    })


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)
