# 📘 Tech Helper: How Our Detection Platform Works
### *A Kid-Friendly & Plain-Language Guide to Our Core Technology Stack*

> **Project:** SKIT AI (2023–2027) — Multi-Modal AI Detection Platform  
> **Audience:** Everyone — from curious beginners and students to engineers  
> **Document Purpose:** Explain the 6 major building blocks of our system in the simplest language possible, showing what they are, why we use them, and where they live in our codebase.

---

## 🗺️ Quick Summary Table

| Technology | Kid Analogy | What We Used | Where It Lives in Code |
|---|---|---|---|
| **1. API Gateway** | The Front-Desk Receptionist / Restaurant Waiter | `FastAPI` (Python) + `Uvicorn` | `services/api-gateway/app/` |
| **2. Authentication** | The Amusement Park Wristband & Secret Password | `JWT` (JSON Web Tokens) + `bcrypt` | `services/api-gateway/app/routers/auth.py` |
| **3. Database Integration** | The Permanent School Filing Cabinet | `PostgreSQL` + `SQLAlchemy 2.0` + `Alembic` | `shared/db/models/`, `alembic/` |
| **4. Object Storage** | The Heavy Toy Locker / Secure Warehouse | `MinIO` (S3-Compatible) + `boto3` | `services/api-gateway/app/utils/storage.py` |
| **5. RabbitMQ Job Queue** | The Ice Cream Shop Order Conveyor Belt | `RabbitMQ` + `aio_pika` | `services/api-gateway/app/utils/queue.py`, `queue_consumer.py` |
| **6. Audio Detection Service** | The Master Sound Detective with Super-Ears | `PyTorch` + `AASIST-L` + `librosa` | `services/audio-service/app/` |

---

## 1. 🚪 API Gateway (FastAPI)

### 🧒 The Kid Analogy: *The Friendly Restaurant Waiter*
Imagine you visit a big, busy pizza restaurant. You sit at a table. You do **not** walk straight into the hot kitchen, grab dough, turn on the ovens, or start talking directly to all the cooking chefs. 

Instead, a **polite waiter** comes to your table. You tell the waiter: *"I would like one pizza, please!"*  
The waiter takes your order, checks if the restaurant is open, walks into the kitchen to give the order slip to the chef, and later brings the hot, fresh pizza back to your table.

An **API Gateway** is that exact waiter! It stands between the user (our web browser) and all the complex AI engines in the background.

### ⚙️ What We Used
* **Technology:** **FastAPI** running on **Uvicorn** (Asynchronous Python Web Server).
* **Why:** FastAPI is lightning fast, automatically checks data to make sure no errors occur, and creates automatic interactive documentation (Swagger UI).

### 📂 Where & How It Is Used in Our Code
* **Entry Point:** [`services/api-gateway/app/main.py`](file:///e:/old_data/AASIST/scratch/dest-repo/services/api-gateway/app/main.py)
* **Endpoints (Routers):**
  * `app/routers/detect.py` — The "order desk" where users send audio/text/image files to be inspected.
  * `app/routers/jobs.py` — Allows users to ask: *"Is my analysis finished yet?"*
  * `app/routers/reports.py` — Gives users their finished PDF or JSON verdict report.
* **How It Works:** When you upload an audio file on the website, the request hits the API Gateway. The Gateway checks if you are logged in, saves the audio file safely into storage, places a job ticket onto the queue, and hands you back a tracking number (e.g., `job_id = "123e4567..."`).

---

## 2. 🎟️ Authentication & Security (JWT + bcrypt)

### 🧒 The Kid Analogy: *The Theme Park Glowing Wristband*
Imagine you go to a giant amusement park. At the entrance gate, you show your ticket and secret password. The guard stamps your hand and gives you a special glowing wristband.

For the rest of the day, whenever you want to ride a roller coaster, the ride operator doesn't ask you for your name, address, or ticket all over again—they just look at your glowing wristband! If the wristband is authentic and has not expired, you get on the ride.

In computer systems:
* Your password is saved using a **one-way secret blender** (called **hashing**).
* Your glowing wristband is called a **Token** (specifically a **JWT**).

### ⚙️ What We Used
* **Password Hashing:** `bcrypt` (scrambles passwords with cryptographic salt so even administrators can never read your actual password).
* **Token Standard:** `JSON Web Tokens (JWT)` with `HS256` digital signature.

### 📂 Where & How It Is Used in Our Code
* **File Locations:** 
  * [`services/api-gateway/app/routers/auth.py`](file:///e:/old_data/AASIST/scratch/dest-repo/services/api-gateway/app/routers/auth.py)
  * [`services/api-gateway/app/utils/security.py`](file:///e:/old_data/AASIST/scratch/dest-repo/services/api-gateway/app/utils/security.py)
* **How It Works:**
  1. **Register:** When a user creates an account, `hash_password(raw_password)` blends the password into a secure scramble like `$2b$12$e8Y...` and stores that in the database.
  2. **Login:** When logging in, the server checks if the blended password matches. If yes, it signs a JWT containing your User ID and role (`user` or `admin`).
  3. **Accessing Services:** Every time your browser asks for analysis or job updates, it sends: `Authorization: Bearer <your_jwt_token>`. The Gateway checks the signature before granting access.

---

## 3. 🗄️ Database Integration (PostgreSQL + SQLAlchemy + Alembic)

### 🧒 The Kid Analogy: *The School Permanent Filing Cabinet*
Imagine your school principal has a steel filing cabinet with neat color-coded folders. Every student has a folder. Inside is your name, your student ID, the clubs you joined, and your report card grades.

Even if the school has a power outage or the computer gets restarted, the papers inside the steel filing cabinet remain completely safe and untouched.

A **Database** is our permanent digital filing cabinet. It makes sure we never forget who our users are or what jobs were submitted.

### ⚙️ What We Used
* **Database Engine:** **PostgreSQL** (the gold-standard open-source relational database).
* **ORM (Translator):** **SQLAlchemy 2.0** — allows Python code to talk to database tables like ordinary Python objects instead of writing raw SQL strings by hand.
* **Version Control for DB:** **Alembic** — tracks database schema changes over time just like Git tracks code changes.

### 📂 Where & How It Is Used in Our Code
* **Models Directory:** [`shared/db/models/`](file:///e:/old_data/AASIST/scratch/dest-repo/shared/db/models/)
  * `user.py` (`users` table): Stores user ID, email, password hash, role (`user`, `admin`, `analyst`).
  * `job.py` (`jobs` table): Stores job status (`queued`, `processing`, `completed`, `failed`), modality (`audio`, `text`, `image`), and file metadata.
  * `report.py` (`reports` table): Tracks generated PDF/JSON forensic reports.
* **Migrations:** [`shared/db/alembic/versions/001_initial_migration.py`](file:///e:/old_data/AASIST/scratch/dest-repo/shared/db/alembic/versions/001_initial_migration.py)
* **How It Works:** When an audio detection job starts, the worker updates the database row from `queued` to `processing`. When the AI finishes, it saves the verdict, timestamp, and marks it `completed`.

---

## 4. 📦 Object Storage (MinIO / S3)

### 🧒 The Kid Analogy: *The Giant Toy Locker vs. The Diary*
In your personal notebook (the Database), you can easily write down short sentences: *"Today I played with my toy car."*  
However, you **cannot** squeeze the actual, physical 5-pound metal toy car inside the pages of your paper notebook! If you try, the notebook rips and gets destroyed!

Instead, you put the heavy toy car inside a **large storage locker** (Object Storage) and write down the locker number (`Locker #42`) in your notebook.

That is why we use **Object Storage**:
* **Database** stores small notes (like user email, job ID, status).
* **Object Storage** stores big, heavy binary files (like 20 megabyte `.wav` audio files and downloadable PDF reports).

### ⚙️ What We Used
* **Storage Server:** **MinIO** (a private, self-hosted, super-fast storage system that speaks the exact same language as Amazon AWS S3).
* **Client Library:** `boto3` (Python SDK for S3).

### 📂 Where & How It Is Used in Our Code
* **Storage Helper:** [`services/api-gateway/app/utils/storage.py`](file:///e:/old_data/AASIST/scratch/dest-repo/services/api-gateway/app/utils/storage.py)
* **Buckets Created:**
  * `raw-uploads`: Holds the uploaded voice files (e.g. `raw-uploads/audio/{job_id}.wav`).
  * `reports`: Holds the generated forensic detection reports and spectrogram images.
* **How It Works:** When you upload an audio sample, the API Gateway sends the raw file bytes directly to MinIO. It gets back an object key string (`raw-uploads/audio/xyz.wav`). The Gateway saves that tiny string into PostgreSQL so the system always knows where to find the file.

---

## 5. 📬 RabbitMQ Job Queue

### 🧒 The Kid Analogy: *The Ice Cream Shop Order Conveyor Belt*
Imagine 50 children rush into an ice cream shop all at the exact same second, shouting orders. If the ice cream chef tries to make all 50 cones at the same time, the ice cream will melt, the chef will panic, and the whole shop will freeze up and crash!

Instead, the cashier writes each child's order on a ticket and puts the tickets onto a **slow, orderly conveyor belt** (the Queue).  
The ice cream chef in the back calmly picks up **Ticket #1**, makes the cone, hands it out, and then picks up **Ticket #2**.

Even if 1,000 orders arrive at once, none get lost. They wait politely in line until the chef is ready.

### ⚙️ What We Used
* **Message Broker:** **RabbitMQ** (industry-standard asynchronous message queue).
* **Python AMQP Client:** `aio_pika` (asynchronous message consumer and publisher).

### 📂 Where & How It Is Used in Our Code
* **Publisher (Sender):** [`services/api-gateway/app/utils/queue.py`](file:///e:/old_data/AASIST/scratch/dest-repo/services/api-gateway/app/utils/queue.py)
* **Consumer (Worker):** [`services/audio-service/app/services/queue_consumer.py`](file:///e:/old_data/AASIST/scratch/dest-repo/services/audio-service/app/services/queue_consumer.py)
* **Queues Used:** `forensics.audio.detect` (main queue) and `forensics.dlx` (Dead Letter Exchange for jobs that fail repeatedly).
* **How It Works:**
  1. The API Gateway writes a JSON message with the `job_id` and MinIO file key, then drops it into RabbitMQ.
  2. The background Audio Worker pulls the job from RabbitMQ.
  3. If a temporary error occurs, it retries with an exponential delay (1s $\rightarrow$ 2s $\rightarrow$ 4s).
  4. If it fails 3 times, it safely routes the job to the dead-letter queue so it doesn't block other users.

---

## 6. 🎧 Audio Detection Service (AASIST-L)

### 🧒 The Kid Analogy: *The Master Sound Detective with Super-Ears*
Imagine a sound detective who has listened to hundreds of thousands of voices. The detective knows how human lungs, throats, and vocal cords vibrate when a real person speaks.

When an AI computer program makes a fake voice (a deepfake clone), it sounds convincing to normal human ears, but under a magnifying glass, the sound waves have tiny unnatural digital seams, robotic gaps, and mathematical artifacts.

Our **Audio Detection Service** is that superhuman detective! It looks at the sound waves, breaks them into musical frequencies, and announces: *"Aha! This voice has robotic artifacts—it is 98% likely to be an AI clone!"*

### ⚙️ What We Used
* **AI Model:** **AASIST-L** (*Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks*).
* **Machine Learning Framework:** **PyTorch**.
* **Audio Engineering Tools:** **librosa** & **torchaudio** for resampling and acoustic transformation.
* **Decision Engine:** **ThresholdCalibrator** (Sprint 3 Week 1 engine for converting raw logits into human-readable verdicts).

### 📂 Where & How It Is Used in Our Code
* **Model Architecture:** [`services/audio-service/app/models/aasist.py`](file:///e:/old_data/AASIST/scratch/dest-repo/services/audio-service/app/models/aasist.py)
* **Audio Preprocessor:** [`services/audio-service/app/services/audio_preprocessor.py`](file:///e:/old_data/AASIST/scratch/dest-repo/services/audio-service/app/services/audio_preprocessor.py)
  * Resamples audio to exactly 16,000 Hz, converts to single mono channel, and tile-repeats or trims to exactly **64,600 samples** (~4.04 seconds).
* **Inference Wrapper:** [`services/audio-service/app/services/audio_detector.py`](file:///e:/old_data/AASIST/scratch/dest-repo/services/audio-service/app/services/audio_detector.py)
* **Threshold Calibrator:** [`services/audio-service/app/services/threshold_calibrator.py`](file:///e:/old_data/AASIST/scratch/dest-repo/services/audio-service/app/services/threshold_calibrator.py)
* **How It Works:**
  1. The audio file is downloaded from MinIO.
  2. `AudioPreprocessor` converts the raw sound into a standardized tensor `[1, 64600]`.
  3. `AASIST` runs a forward pass through its graph neural network, calculating graph attention over time and frequency.
  4. It outputs raw logit scores.
  5. The `ThresholdCalibrator` applies the baseline EER threshold ($\tau = 1.7633$) and sigmoid transformation to output:
     * `verdict`: `SPOOF` (AI-Generated) or `BONAFIDE` (Real Human)
     * `calibrated_probability`: e.g. `0.9421` (94.2% AI confidence)

---

## 🔄 The Big Picture: How They All Work Together

Here is what happens in just 3 seconds when a user uploads a voice recording:

```
[User Browser]
       │
       ▼ (1) Upload "audio.wav"
[API Gateway : FastAPI]
       │
       ├──► (2) Checks Wristband Token (Auth JWT)
       ├──► (3) Saves heavy audio file to Locker (MinIO S3)
       ├──► (4) Writes "Status: QUEUED" in Diary (PostgreSQL)
       └──► (5) Pushes order ticket to Conveyor Belt (RabbitMQ)
                     │
                     ▼
           [RabbitMQ Queue]
                     │
                     ▼ (6) Worker pulls ticket
       [Audio Detection Service]
                     │
                     ├──► (7) Downloads "audio.wav" from MinIO
                     ├──► (8) Preprocesses sound to 64,600 samples
                     ├──► (9) Super-Ear AASIST-L AI inspects sound
                     └──► (10) ThresholdCalibrator calculates verdict
                                 │
                                 ▼
                     (11) Updates Database to "COMPLETED"
                     (12) Generates Spectrogram & PDF report in MinIO
                                 │
                                 ▼
[User sees final result: "🚨 98% AI Generated (Deepfake Detected)!"]
```

---

## 📖 Mini Technical Glossary (Simple Words for Big Concepts)

* **API (Application Programming Interface):** A standardized way for different software programs to talk to each other politely.
* **Endpoint:** A specific web address (like `/api/v1/detect/audio`) where a service listens for requests.
* **JWT (JSON Web Token):** A secure digital badge passed in headers to prove who you are without sending your password repeatedly.
* **Hash:** A mathematical blender. You can turn "secret123" into "a94f8b...", but nobody on earth can turn "a94f8b..." back into "secret123".
* **ORM (Object-Relational Mapping):** Software that lets programmers treat database tables like regular Python variables.
* **Bucket:** A named folder inside Object Storage (like a folder in Google Drive or Amazon S3).
* **Asynchronous (Async):** Handing off a slow job to someone else so you can keep helping the next person in line without waiting around.
* **Worker:** A background program that continuously sits and waits for jobs to arrive in a queue.
* **EER (Equal Error Rate):** The point where an AI is equally unlikely to falsely accuse a human voice as it is to accidentally let a fake voice pass. Our EER is **0.9917%**!
* **Logit:** The raw uncalibrated mathematical score that a neural network outputs before it gets converted into a percentage.
