# %%
# 구조
# 1. 질문(START)
# 2. 과제 표준을 어떻게 계산하는지 / 공제액이 얼마인지 / 공정시장 가액비율이 얼마인지를 각각 별도 SubGraph로 계산
# 3. 위 3가지 정보를 기준으로 과세표준 계산
# 4. 종합부동산세를 계산
# 5. 답변 전달(END)

# %%
# 과제 표준 계산식 Node
# 1. 질문(tax_base_equation_question)
# 2. 검색(retriever)
# 3. 답변 생성(수식)
# 4. 답변 전달(END)

# %%
# 공제액 확인 Node
# 1. 질문(tax_deduction_question)
# 2. 검색(retriever)
# 3. 답변 생성(공제액)
# 4. 답변 전달(END)

# %%
# 공정시장 가액비율 확인 Node
# 1. 질문(market_ratio_question)
# 2. Web Search
# 3. 답변 생성(공정시장 가액비율)
# 4. 답변 전달(END)

# %%
#환경 설정 load

# %%
from dotenv import load_dotenv

load_dotenv()

# %%
# State 선언 및 Graph Builder 생성

# %%
from typing_extensions import TypedDict
from langgraph.graph import StateGraph

# state 정의
class AgentState(TypedDict):
    query: str
    answer: str # 세율
    tax_base_equation: str # 과세표준 계산 수식
    tax_deduction: str # 공제액
    market_ratio: str # 공정시장 가액비율
    tax_base: str # 과세표준 계산

# graph builder 생성
graph_builder = StateGraph(AgentState)

# %%
# Vector_store 생성

# %%
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1500,
    chunk_overlap = 100,
    separators=['\n\n','\n']
)

# %%
from langchain_community.document_loaders import TextLoader

text_path = './documents/real_estate_tax.txt'
loader = TextLoader(text_path)
document_list = loader.load_and_split(text_splitter)

# %%
from langchain_chroma import Chroma
from langchain_upstage import UpstageEmbeddings

#embeddings = UpstageEmbeddings(model="solar-embedding-2-passage")
embedding_function = UpstageEmbeddings(model="solar-embedding-2-query")
#vector_store = Chroma.from_documents(
#    documents=document_list,
#    embedding=embeddings,
vector_store = Chroma(
    embedding_function=embedding_function,
    collection_name='real_estate_tax_collection',
    persist_directory='./real_estate_tax_collection'
)

retriever = vector_store.as_retriever(search_kwargs={'k':3})

# %%
# 사용자 질문
query = '5억짜리 집 1채, 10억짜리 집 1채, 20억짜리 집 1채를 가지고 있을 때 세금을 얼마나 내나요?'

# %%
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage
from langsmith import Client


# 공용 rag prompt
client = Client()
rag_prompt  = client.pull_prompt("rlm/rag-prompt",dangerously_pull_public_prompt=True)

# 공용 llm
llm = ChatUpstage(model="solar-pro4")
simple_llm = ChatUpstage(model="solar-mini4")

# %%
# 과세표준 계산 수식을 가져오는 Node

# %%
tax_base_retrieval_chain = (
    {'context':retriever, 'question': RunnablePassthrough()} 
    | rag_prompt 
    | llm 
    | StrOutputParser()
)

tax_base_equation_prompt = ChatPromptTemplate.from_messages([
    ('system' '사용자의 질문에서 과세표준을 계산하는 방법을 수식으로 나타내주세요. 부연설명 없이 수식만 리턴해주세요.'),
    ('human','{tax_base_equation_information}')
])

tax_base_equation_chain = (
    {'tax_base_equation_information': RunnablePassthrough()} 
    | tax_base_equation_prompt
    | llm 
    | StrOutputParser()
)

tax_base_chain = {'tax_base_equation_information': tax_base_retrieval_chain} | tax_base_equation_chain

def get_tax_base_equation(state: AgentState):
    tax_base_equation_question = '주택에 대한 종합부동산세 계산 시 과세표준을 계산하는 방법을 알려주세요.'
    tax_base_equation = tax_base_chain.invoke(tax_base_equation_question)
    return {'tax_base_equation':tax_base_equation}

# %%
# 공제액 찾아오기

# %%
tax_deduction_chain = (
    {'context': retriever, 'question':RunnablePassthrough()} 
    | rag_prompt
    | llm 
    | StrOutputParser()
)

def get_tax_deduction(state: AgentState):
    tax_deduction_question = '주택에 대한 종합부동산세 계산 시 공제금액을 알려주세요.'
    tax_deduction = tax_deduction_chain.invoke(tax_deduction_question)
    return {'tax_deduction':tax_deduction}

# %%
# 공정시장 가액비율 찾아오기

# %%
from datetime import date
from langchain_tavily import TavilySearch

# https://docs.langchain.com/oss/javascript/integrations/tools/tavily_search 페이지 참고
tavily_search_tool = TavilySearch(
    max_results=3,
    #topic="general",
    include_answer=True,
    include_raw_content=True,
    include_images=True,
    search_depth="advanced",
)

market_ratio_prompt = ChatPromptTemplate.from_messages([
    ('system',f'아래 정보를 기반으로 공정시장 가액비율을 계산해주세요. 부연설명 없이 답변해주세요.\n\nContext:\n{{context}}'),
    ('human','{query}')
])

# node 생성 (web_search)
def get_market_ratio(state: AgentState):
    market_ratio_question = f'오늘 날짜:({date.today()})에 해당하는 주택 공시가격 공정시장가액비율'
    context = tavily_search_tool.invoke(market_ratio_question)
    market_ratio_chain = (
        market_ratio_prompt
        | llm
        | StrOutputParser()
    )
    market_ratio = market_ratio_chain.invoke({'context':context,'query':market_ratio_question})
    return {'market_ratio': market_ratio}

# %%
# 과제표준 계산하기


# %%
from langchain_core.prompts import PromptTemplate

tax_base_caculation_prompt = PromptTemplate.from_template("""
주어진 내용을 기반으로 과세표준을 계산해주세요.

과세표준 계산 공식: {tax_base_equation}
공제금액: {tax_deduction}
공정시장가액비율: {market_ratio}
사용자 주택 공시가격 정보: {query}""")

def calculate_tax_base(state: AgentState):
    tax_base_equation = state['tax_base_equation']
    tax_deduction = state['tax_deduction']
    market_ratio = state['market_ratio']
    query = state['query']
    tax_base_caculation_chain = (
        tax_base_caculation_prompt
        | llm
        | StrOutputParser()
    )
    tax_base = tax_base_caculation_chain.invoke({
        'tax_base_equation': tax_base_equation,
        'tax_deduction': tax_deduction,
        'market_ratio': market_ratio,
        'query': query
    })
    print(f'tax_base == {tax_base}')
    return {'tax_base':tax_base}

# %%
tax_rate_calculation_prompt = ChatPromptTemplate.from_messages([
    ('system','''당신은 종합부동산세 계산 전문가입니다. 아래 문서를 참고해서 사용자의 질문에 대한 종합부동산세를 계산해주세요.

종합부동산세 세율:{context}'''),
    ('human','''과세표준과 사용자가 소지한 주택의 수가 아래와 같을 때 종합부동산세를 계산해주세요.

과세표준:{tax_base}
주택 수:{query}''')
])

def calculate_tax_rate(state: AgentState):
    query = state['query']
    tax_base = state['tax_base']
    context = retriever.invoke(query)
    tax_rate_chain = (
        tax_rate_calculation_prompt
        | llm
        | StrOutputParser()
    )
    tax_rate = tax_rate_chain.invoke({
        'context':context,
        'tax_base':tax_base,
        'query':query
    })
    print(f'tax_rate == {tax_rate}')
    return {'answer':tax_rate}

# %%
graph_builder.add_node('get_tax_base_equation',get_tax_base_equation)
graph_builder.add_node('get_tax_deduction',get_tax_deduction)
graph_builder.add_node('get_market_ratio',get_market_ratio)
graph_builder.add_node('calculate_tax_base',calculate_tax_base)
graph_builder.add_node('calculate_tax_rate',calculate_tax_rate)

# %%
from langgraph.graph import START, END

graph_builder.add_edge(START,'get_tax_base_equation')
graph_builder.add_edge(START,'get_tax_deduction')
graph_builder.add_edge(START,'get_market_ratio')
graph_builder.add_edge('get_tax_base_equation','calculate_tax_base')
graph_builder.add_edge('get_tax_deduction','calculate_tax_base')
graph_builder.add_edge('get_market_ratio','calculate_tax_base')
graph_builder.add_edge('calculate_tax_base','calculate_tax_rate')
graph_builder.add_edge('calculate_tax_rate',END)

# %%
graph = graph_builder.compile()
