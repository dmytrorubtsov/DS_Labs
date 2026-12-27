from pathlib import Path
import ollama

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
IMAGE = BASE_DIR / "network.png"

MODELS = ["gemma3:4b", "qwen3-vl:4b-instruct"]
OPTIONS = {"temperature": 0.2, "num_ctx": 4096, "num_predict": 384}

client = ollama.Client(host="http://127.0.0.1:11434", timeout=600.0)


def save_result(file, title, prompt, answer, response):
    duration = (response.total_duration or 0) / 1e9
    load_time = (response.load_duration or 0) / 1e9
    tokens = response.eval_count or 0
    eval_time = (response.eval_duration or 0) / 1e9
    speed = tokens / eval_time if eval_time else 0

    text = (
        f"{title}\n"
        f"Prompt: {prompt}\n"
        f"Answer:\n{answer}\n"
        f"Total duration: {duration:.2f} s\n"
        f"Model load duration: {load_time:.2f} s\n"
        f"Generated tokens: {tokens}\n"
        f"Generation speed: {speed:.2f} tokens/s\n"
        f"Done reason: {response.done_reason}\n"
    )
    print(text)
    file.write(text + "\n")
    file.flush()


def run_chat(model, file):
    prompts = [
        "My workstation WS-17 cannot access websites. Help me diagnose the problem. "
        "Suggest two initial checks briefly.",

        "The default gateway and 1.1.1.1 respond to ping, but DNS queries time out. "
        "What is the likely cause, and what should I check next?",

        "Summarize the diagnosis in two sentences, including the workstation name.",
    ]

    messages = []
    for i, prompt in enumerate(prompts, start=1):
        print(f"Running chat turn {i}...", flush=True)
        messages.append({"role": "user", "content": prompt})
        response = client.chat(model=model, messages=messages, options=OPTIONS)
        answer = response.message.content
        messages.append({"role": "assistant", "content": answer})
        save_result(file, f"CHAT - turn {i}", prompt, answer, response)


def run_generation(model, file):
    print("Running text generation...", flush=True)
    prompt = (
        "Write a single read-only PowerShell command that lists network interface "
        "names and their IPv4 addresses, excluding IPv4 loopback addresses. "
        "Return only the command."
    )
    response = client.generate(model=model, prompt=prompt, options=OPTIONS)
    save_result(file, "TEXT GENERATION", prompt, response.response, response)


def run_image_analysis(model, file):
    print("Running image analysis...", flush=True)
    prompt = (
        "Analyze this network topology and answer the four questions in order. "
        "1. What is the server's IP address? "
        "2. Which devices are connected, and in what order? "
        "3. Are the workstation and server in the same IPv4 subnet? Explain briefly. "
        "4. Is HTTPS access from the workstation to the server allowed? "
        "If the diagram does not provide enough information, say so."
    )
    response = client.chat(
        model=model,
        messages=[{
            "role": "user",
            "content": prompt,
            "images": [IMAGE.read_bytes()],
        }],
        options=OPTIONS,
        keep_alive=0,
    )
    save_result(file, "IMAGE ANALYSIS (network.png)", prompt, response.message.content, response)


def run_model(model):
    path = RESULTS_DIR / (model.replace(":", "_") + ".txt")
    print(f"\n=== {model} ===")

    with path.open("w", encoding="utf-8") as file:
        file.write(f"Model: {model}\nOptions: {OPTIONS}\n\n")
        run_chat(model, file)
        run_generation(model, file)
        run_image_analysis(model, file)

    print(f"Saved: {path.name}")


if __name__ == "__main__":
    RESULTS_DIR.mkdir(exist_ok=True)
    for model in MODELS:
        run_model(model)
