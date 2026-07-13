# LLM Optimizer using KV Caching

## Overview

LLM Optimizer is a web-based application that demonstrates how Key-Value (KV) caching improves the inference speed of Large Language Models (LLMs). The project compares text generation with and without KV caching and provides performance metrics such as execution time, throughput, speedup, and FLOPs saved.

The application is built using Python and Flask and offers an interactive interface for benchmarking the efficiency of KV caching.

---

## Features

* Compare inference with and without KV caching.
* Measure response time and token generation speed.
* Calculate FLOPs saved during generation.
* Interactive web interface for benchmarking.
* REST API endpoints for model inference and performance testing.
* Lightweight and easy-to-run Flask backend.

---

## How KV Caching Works

During autoregressive text generation, LLMs repeatedly compute attention for previously generated tokens. KV caching stores the keys and values generated in earlier steps and reuses them instead of recomputing them.

### Benefits of KV Caching

* Reduces redundant computations.
* Increases inference speed.
* Lowers computational cost.
* Improves throughput for long sequences.
* Saves GPU and CPU resources.

---

## Tech Stack

### Backend

* Python
* Flask
* NumPy
* Transformers
* PyTorch

### Frontend

* HTML
* CSS
* JavaScript

---

## Project Structure

```text
llm_optimizer/
│
├── app.py                 # Flask server
├── inference.py           # Inference logic
├── requirements.txt       # Dependencies
├── templates/
│   └── index.html         # Frontend UI
├── static/
│   ├── css/
│   └── js/
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/prajaktaghyar/llm_optimization.git
cd llm_optimization
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment.

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

Open your browser and visit:

```text
http://localhost:5000
```

---

## Sample Benchmark Result

```text
Prompt: "What is a KV cache in large language models?"

With KV Cache:
Time: 278.26 ms
Throughput: 115.0 tokens/s

Without KV Cache:
Time: 761.14 ms
Throughput: 42.0 tokens/s

Speedup: 2.74×
FLOPs Saved: 98.4%
```

---

## API Endpoints

| Method | Endpoint          | Description            |
| ------ | ----------------- | ---------------------- |
| GET    | `/`               | Open the web interface |
| POST   | `/api/benchmark`  | Run benchmark          |
| GET    | `/api/health`     | Health check           |
| GET    | `/api/model-info` | Model information      |

---

## Future Improvements

* Support for multiple transformer models.
* GPU benchmarking.
* Real-time performance visualization.
* Memory usage analysis.
* Comparative analysis across different sequence lengths.

---

## Contributing

Contributions are welcome. Feel free to fork the repository and submit pull requests.

---

## License

This project is licensed under the MIT License.

---

## Author

**Prajakta Ghyar**

B.Tech in Artificial Intelligence Engineering
