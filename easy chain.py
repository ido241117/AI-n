from langchain_community.llms import CTransformers
from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence

# Cau hinh
model_file = r"D:\Project C\AI\code\vinallama-7b-chat.Q2_K.gguf"  # dùng raw string

# Load LLM
def load_llm(model_file):
    llm = CTransformers(
        model=model_file,
        model_type="llama",
        max_new_tokens=10,
        temperature=0.1,
        local_files_only=True
    )
    return llm

# Tạo prompt template
def creat_prompt(template):
    prompt = PromptTemplate(template=template, input_variables=["question"])
    return prompt

def create_simple_chain(prompt, llm):
    # Dùng RunnableSequence thay cho LLMChain
    chain = prompt | llm
    return chain

# Chạy thử chain

# Template nhận biến question
template = """<|im_start|>system
Bạn là một trợ lí AI hữu ích.
<|im_end|>
<|im_start|>user
{question}<|im_end|>
<|im_start|>assistant"""

prompt = creat_prompt(template)
llm = load_llm(model_file)
chain = create_simple_chain(prompt, llm)

# Nhập một câu hỏi và trả về một câu trả lời duy nhất
question = input("Nhập câu hỏi: ")
result = chain.invoke({"question": question})
print(result)

