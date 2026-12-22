# %%
# 노드
# 1. 질문(START)
# 2. 검색(Retrieve)
# 3. 문서 검증 ( 통과하지 못하면 END / 통과하면 '5'번 노드로 이동 )
# 4. 질문 재작성(Rewrite) ( 재 작성 후 ‘2’번 노드부터 재 수행 )
# 5. 답변 생성(Generate)
# 6. Hallucination 확인 (통과하지 못하면 '5'번 노드로 재 이동 / 통과하면 '7'번 노드로 이동
# 7. 질문과 관련된 답변이 맞는지 확인 ( 통과하지 못하면 '4'번 노드부터 수행 / 통과하면 '8'번 노드로 이동 )
# 8. 답변 전달(END)

# %%
from dotenv import load_dotenv

load_dotenv()

# %%
# 생성해둔 chroma db 불러오기
from langchain_chroma import Chroma
from langchain_upstage import UpstageEmbeddings

embeddings = UpstageEmbeddings(model="solar-embedding-2-passage")

vector_store = Chroma(
    collection_name='income_tax_collection',
    persist_directory='./income_tax_collection',
    embedding_function=embeddings
)

retriever = vector_store.as_retriever(search_kwargs={'k':3})

# %%
from typing_extensions import List, TypedDict
from langchain_core.documents import Document
from langgraph.graph import StateGraph

# state 정의
class AgentState(TypedDict):
    query: str
    context: List[Document]
    answer: str
    rewrite: int # rewrite count를 측정하여 무한 루프에 빠지는것을 방지하기 위함

# graph builder 생성
graph_builder = StateGraph(AgentState)

# %%
from langchain_upstage import ChatUpstage

llm = ChatUpstage(model="solar-pro4-260806")

# %%
# node 생성 (retrieve)
def retrieve(state: AgentState):
    query = state['query']
    docs = retriever.invoke(query)
    return {'context': docs}

# %%
from langsmith import Client
#from langchain_core.prompts import PromptTemplate
#from langchain_core.messages import AIMessage
client = Client()

#generate_prompt = PromptTemplate.from_template(f"""
#You are an assistant for question-answering tasks. 
#Use the following pieces of retrieved context to answer the question. 
#When answering questions regarding income tax, please base your responses on the "comprehensive income tax base" as defined in Article 55 of the Income Tax Act.
#If additional information is required, please first provide a calculated figure based on the assumption that no other variables are taken into account, and then request the necessary further information.
#If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.
#Question: {{question}} 
#Context: {{context}} 
#Answer:
#""")

# generate에 prompt를 손쉽게 전달하기 위해 langsmith에서 제공하는 prompt를 사용
generate_prompt = client.pull_prompt("rlm/rag-prompt",dangerously_pull_public_prompt=True)

generate_llm = ChatUpstage(model="solar-pro4-260806",max_tokens=100)
# node 생성 (generate)
def generate(state: AgentState):
    print('generate entered')
    context = state['context']
    query = state['query']
    generate_chain = generate_prompt | generate_llm
    #response = AIMessage(content=generate_chain.invoke({'question': query, 'context': context}))
    response = generate_chain.invoke({'question': query, 'context': context})
    return {'answer': response}

# %%
from langsmith import Client
from typing import Literal
client = Client()
# generate에 prompt를 손쉽게 전달하기 위해 langsmith에서 제공하는 prompt를 사용
doc_relevance_prompt = client.pull_prompt("langchain-ai/rag-document-relevance", dangerously_pull_public_prompt=True)

# node 생성 (문서 검증)
def check_doc_relevance(state: AgentState) -> Literal['relevant','irrelevant']:
    context = state['context']
    query = state['query']
    doc_relevance_chain = doc_relevance_prompt | llm
    response = doc_relevance_chain.invoke({'question': query, 'documents': context})
    print(f'doc relevance response: {response}')
    if response['Score'] == 1:
        return 'relevant'
    
    return 'irrelevant'

# %%
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
dictionary = ['사람과 관련된 표현 -> 거주자']

rewrite_prompt = PromptTemplate.from_template(f"""
사용자의 질문을 보고, 우리의 사전을 참고해서 사용자의 질문을 변경해주세요.
사전: {dictionary}
질문: {{query}}"""
)

# node 생성 (rewrite)
def rewrite(state: AgentState):
    query = state['query']
    rewrite_cnt = state['rewrite']
    rewrite_chain = rewrite_prompt | llm | StrOutputParser()
    rewrite_cnt += 1
    response = rewrite_chain.invoke({'query': query})
    return {'query': response, 'rewrite': rewrite_cnt}


# %%

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import Literal

hallucination_prompt = PromptTemplate.from_template("""
You are a teacher tasked with evaluating whether a student's answer is based on facts or not,
Given facts, which are excerpts from income tax law, and a student's answer;
If the student's answer is based on facts, respond with "not hallucinated",
If the student's answer is not based on facts, respond with "hallucinated".

facts: {facts}
student_answer: {student_answer}
""")

hallucination_llm = ChatUpstage(model="solar-pro4-260806",temperature=0)

# node 생성 (문서 검증)
def check_hallucination(state: AgentState) -> Literal['hallucinated','not hallucinated']:
    context = state['context']
    answer = state['answer']
    hallucination_chain = hallucination_prompt | hallucination_llm | StrOutputParser()
    response = hallucination_chain.invoke({'student_answer': answer, 'facts': context})
    print(f'hallucination response: {response}')
    return response

# %%
from langsmith import Client
from typing import Literal
client = Client()

# generate에 prompt를 손쉽게 전달하기 위해 langsmith에서 제공하는 prompt를 사용
helpfulness_prompt = client.pull_prompt("langchain-ai/rag-answer-helpfulness", dangerously_pull_public_prompt=True)

# node 생성 (문서 검증)
def check_helpfulness_grader(state: AgentState):
    answer = state['answer']
    query = state['query']
    rewrite_cnt = state['rewrite']
    helpfulness_chain = helpfulness_prompt | llm
    response = helpfulness_chain.invoke({'question': query, 'student_answer': answer})
    print(f'helpfulness response: {response}')
    if response['Score'] == 1:
        return 'helpful'
    
    if rewrite_cnt == 2:
        print('unhelpfulButNotRewrite')
        return 'unhelpfulButNotRewrite'
    
    return 'unhelpful'

def check_helpfulness(state: AgentState):
    return state

# %%
#query = '연봉 5000만원인 직장인의 소득세는?'
#context = retriever.invoke(query)

#for document in context:
#    print(document)

#generate_state = {'query': query, 'context':context}
#answer = generate(generate_state)
#print(f'answer == {answer}')

#hallucination_state = {'answer': answer, 'context': context}
#check_hallucination(hallucination_state)

#helpfulness_state = {'query':query, 'answer':answer}
#check_helpfulness(helpfulness_state)

# %%
# node 추가
graph_builder.add_node('retrieve', retrieve)
graph_builder.add_node('generate', generate)
graph_builder.add_node('rewrite', rewrite)
graph_builder.add_node('check_helpfulness', check_helpfulness)

# %%
from langgraph.graph import START, END

# Edge 추가
graph_builder.add_edge(START, 'retrieve')
graph_builder.add_conditional_edges(
    'retrieve',
    check_doc_relevance,
    {
        'relevant': 'generate',
        'irrelevant': END
    }                                    
)
graph_builder.add_conditional_edges(
    'generate',
    check_hallucination,
    {
        'hallucinated': 'generate',
        'not hallucinated': 'check_helpfulness'
    }
)
graph_builder.add_conditional_edges(
    'check_helpfulness',
    check_helpfulness_grader,
    {
        'unhelpful': 'rewrite',
        'unhelpfulButNotRewrite': END,
        'helpful': END
    }
)
graph_builder.add_edge('rewrite','retrieve')

# %%
graph = graph_builder.compile()
