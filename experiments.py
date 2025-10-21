from transformers import AutoModelForCausalLM, AutoTokenizer
import json
from reward import compute_reward

#model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", device_map = "cuda")
#tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")

with open("data/decent_accuracy.json", "r") as f:
    dataset = json.load(f)

questions = []
answers = []
correct_answers = 0
counter = 0
qa_list = []
decent_accuracy_list = []
for i, element in enumerate(dataset):
    response, answer = element["generations"], element["answer"]
    reward = compute_reward(response, answer, None)
    counter += reward
    qa_list.append(element)
    if i % 8 == 7:
        print(counter)
        print(qa_list[0]["question"])
        if counter <= 6 and counter >= 2:
            decent_accuracy_list.extend(qa_list)
        qa_list = []
        counter = 0
    correct_answers += reward
    with open("decent_accuracy.json", "w") as f:
        json.dump(decent_accuracy_list, f)
    '''
    question = element["question"]
    answers = element["answer"]
    messages = [
        {"role": "user", "content": f"Think concisely. {question}"}
    ]

    model_inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True, 
        return_tensors = "pt"
    ).to("cuda")

    generations = model.generate(model_inputs, max_new_tokens=4096, temperature=0.7)

    print(tokenizer.batch_decode(generations, skip_special_tokens=True))
    print(generations.shape)
    exit()'''
print(correct_answers / len(dataset))