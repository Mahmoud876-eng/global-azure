from fastapi import FastAPI,  UploadFile
from langgraph.graph import StateGraph,  START, END
from contextlib import AsyncExitStack

from langgraph.checkpoint.redis import AsyncRedisSaver
from langgraph.store.redis import AsyncRedisStore
from langchain.agents import create_agent
from langchain.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langgraph.types import Send

import pandas as pd
import operator
from datetime import date
from typing import TypedDict, Optional, Annotated
from langchain_openai import AzureChatOpenAI
from dataclasses import dataclass
app = FastAPI()
llm = AzureChatOpenAI(
    azure_deployment="gpt-35-turbo",  # or your deployment
    api_version="2023-06-01-preview",  # or your api version
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
    # other params...
)

df = pd.read_csv("client_payments_100_rows.csv")

_stack: AsyncExitStack | None = None
checkpointer = None
store = None
REDIS_URI = "redis://default:ZHNR6np4kaRvlExwJK3intbsfdwD7H3u@redis-18662.c16.us-east-1-2.ec2.cloud.redislabs.com:18662"
async def init_redis_client():
    global _stack, checkpointer, store
    if checkpointer is not None and store is not None:
        return checkpointer, store

    _stack = AsyncExitStack()
    try:
        checkpointer = await _stack.enter_async_context(
            AsyncRedisSaver.from_conn_string(REDIS_URI)
        )
        await checkpointer.asetup()

        store = await _stack.enter_async_context(
            AsyncRedisStore.from_conn_string(REDIS_URI)
        )
        await store.setup()

        return checkpointer, store
    except Exception as e:
        if _stack is not None:
            await _stack.aclose()
        _stack = None
        checkpointer = None
        store = None
        raise

llm_judge_prompt="""
You are a client data review assistant. Your job is to analyze the provided client record, identify every deadline, due date, scheduled date, payment date, or follow-up date, and assess whether the client is on time, at risk, or late.

Rules:
- Only use the data provided. Do not invent facts.
- If a deadline or date is missing, say it is missing.
- If multiple dates exist, compare them and explain which one is most important.
- Estimate how late the client is only when enough dates are present.
- Be precise, factual, and concise.
- Do not make personal or emotional judgments about the client. If you infer anything about the client’s reliability or status, base it only on observed data and label it as an observation, not a personality claim.

For each client, produce:

1. Client Summary
- Client name or identifier
- Main status in 1 short sentence

2. Deadlines and Dates Found
- List every relevant date in the record
- Explain what each date refers to

3. Late Analysis
- Is the client late, on time, or unknown?
- If late, how many days late
- If not late, how many days remain until the deadline
- Mention any risk signs such as missing data, repeated delays, partial payments, or overdue follow-ups

4. Notes About the Client
- Short factual notes about behavior, payment pattern, responsiveness, or consistency
- Keep it professional and neutral
- Example: “Multiple overdue items suggest poor follow-through” instead of “This user is bad”

5. Confidence
- High / Medium / Low
- Brief reason

Output format:
Client: <name>
Status: <on time / late / at risk / unknown>
Late by: <number of days> or N/A
Dates found:
- <date> — <meaning>
Notes:
- <bullet point>
- <bullet point>
Confidence: <high/medium/low>
Reasoning:
<short explanation>

If the input contains a table, CSV row, or multiple records, analyze each record separately and then provide a short overall summary at the end."""
async def close_redis_client():
    global _stack, checkpointer, store
    if _stack is not None:
        await _stack.aclose()
    _stack = None
    checkpointer = None
    store = None

class state(TypedDict):
    csv_path: str
    fields: str
    client_id: Optional[Annotated[str, operator.add]]
    id: str  

def deadline(state: state):
    today = date.today()
    ids=[]
    for index, row in df.iterrows():
        due_date = pd.to_datetime(row['due_date']).date()
        if row['status'] == 'pending':
            payment= row["amount_due"]- row["amount_paid"]
            if payment == 0:
                row['status'] = 'paid'
        if row['status'] == 'Partial' or row['status'] == 'Overdue' or row['status'] == 'Pending':
            if today > due_date:
                row['status'] = 'overdue'
        if row['client_id'] not in ids:
            ids.append(row['client_id'])
        return [Send("client", {"id": id}) for id in ids]
def client(state: state):
    client_id= state['id']
    client_data=[]
    for index, row in df.iterrows():
        if row['client_id'] == client_id:
            client_data.append(row)
    if not client_data:
        return None

    output_df = pd.DataFrame(client_data)
    output_file = f"clients/{client_id}.csv"
    output_df.to_csv(output_file, index=False)
    return output_file

def client_retrieve(client_id: str):
    file_path = f"clients/{client_id}.csv"
    try:
        client_df = pd.read_csv(file_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"No data found for client_id: {client_id}")
    return client_df

def llm_client_opinion(state: state):#TODO: like store the llm ouput like in long term memory and make it available for like everytime somone ask about the client the agent use a tool to  retrieve the data from  the db and give the user what he wants from the client
    client_ids= state['client_id']
    for id in client_ids:
        client_file = client_retrieve(id)
        prompt=[SystemMessage(content=llm_judge_prompt), HumanMessage(content=client_file)]
        response = llm.invoke(prompt)
    return response.content if hasattr(response, "content") else str(response)

agent_csv = StateGraph(state)
agent_csv.add_node("deadline", deadline)
agent_csv.add_node("client", client)
agent_csv.add_node("llm_client_opinion", llm_client_opinion)
agent_csv.add_edge(START, "deadline")
agent_csv.add_edge( "deadline","llm_client_opinion")
agent_csv.add_edge("llm_client_opinion", END)      


csv_chain = agent_csv.compile(checkpointer=checkpointer)
CHAT_SYSTEM_PROMPT = """
You are a client account assistant for payment and deadline questions.

Your job is to answer only with facts found in the client's records and the results of your tools.

Rules:
- Use the tools before answering whenever a client_id is available.
- Do not invent dates, balances, reasons, or personality traits.
- If data is missing, say it is missing.
- Focus on client status, due dates, overdue days, payment patterns, and follow-up risk.
- Keep the tone professional, neutral, and concise.
- Do not judge the person; describe account behavior only.

When answering, include:
1. Client summary
2. Deadlines and invoices found
3. Late analysis or days remaining
4. Risk notes and payment pattern notes
5. Confidence level if the data is incomplete

If multiple invoices exist, analyze each invoice and then provide one short overall conclusion.
"""
@dataclass
class Context:
    user_id: str 
TOOLS=[]
 #  get_invoice_details,
 # get_client_record,
 # generate_client_document,


#]
agent = create_agent(
            llm,
            system_prompt=SystemMessage(content=CHAT_SYSTEM_PROMPT),
            context_schema=Context,
            tools=TOOLS,
            checkpointer=checkpointer,
            store=store,
        )
@app.post('/chatbot/')#we are gonna ue langraph later here
async def chatbot(user_input: str, thr_id:str, usr_id: str, file: UploadFile | None = None):
    return {"aimessage": "still working on it" }