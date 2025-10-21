from transformers import AutoTokenizer
import json

MODEL_NAME = "Qwen/Qwen3-1.7B"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

with open("data/dataset.json", "r") as f:
    dataset = json.load(f)

all_messages = []
all_questions = []
all_answers = []
for element in dataset:
    for i in range(8):
        question = element["question"]
        all_questions.append(question)
        answers = element["answer"]
        all_answers.append(answers)
        messages = [
            {"role": "user", "content": f"{question}"}
        ]
        text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,  # Set to False to strictly disable thinking
        )
        all_messages.append(text)

from vllm import LLM, SamplingParams

# Configurae the sampling parameters (for thinking mode)
sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=32768)

# Initialize the vLLM engine
llm = LLM(model=MODEL_NAME)


saves = []


# Generate outputs
outputs = llm.generate(all_messages, sampling_params)

for i, output in enumerate(outputs):
    prompt = output.prompt
    generated_text = output.outputs[0].text
    saves.append({"generations": generated_text, "answer": all_answers[i], "question": all_questions[i]})

with open("outputs2.json", "w") as f:
    json.dump(saves, f, indent=4)