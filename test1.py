from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from pathlib import Path
import os

# ==================== 加载环境变量 ====================
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)

# ==================== 定义工具 ====================
def multiply(a: int, b: int) -> int:
    """Multiply a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b

def add(a: int, b: int) -> int:
    """Adds a and b.

    Args:
        a: first int
        b: second int
    """
    return a + b

def divide(a: int, b: int) -> float:
    """Divide a by b.

    Args:
        a: first int
        b: second int
    """
    return a / b

tools = [add, multiply, divide]

# ==================== 初始化LLM ====================
api_key = os.getenv("DASHSCOPE_API_KEY")
print(f"读取到的API Key: {api_key[:10]}..." if api_key else "❌ 未读取到.env")

llm = ChatOpenAI(
    model="qwen-plus",
    openai_api_key=api_key,
    openai_api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
    temperature=0.7,
)
llm_with_tools = llm.bind_tools(tools)

# ==================== 构建LangGraph（带断点） ====================
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import tools_condition, ToolNode
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# System message
sys_msg = SystemMessage(content="You are a helpful assistant tasked with performing arithmetic on a set of inputs.")

# Node：助手节点（生成工具调用）
def assistant(state: MessagesState):
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}

# Graph构建
builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

# 定义边
builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", tools_condition)
builder.add_edge("tools", "assistant")

# 关键：编译时设置断点（执行tools前中断）+ 启用checkpointer
memory = MemorySaver()
graph = builder.compile(
    interrupt_before=["tools"],  # tools节点执行前中断
    checkpointer=memory,
    # 可选：也可以设置interrupt_after=["assistant"]，助手节点执行后中断
)

# ==================== 测试断点效果（核心逻辑） ====================
# 1. 初始输入
initial_input = {"messages": HumanMessage(content="Multiply 2 and 3")}
thread = {"configurable": {"thread_id": "1"}}  # 线程ID，用于追踪状态

# 2. 执行graph，直到断点触发（不会执行tools节点）
print("===== 第一步：执行到tools节点前的断点 =====")
# 使用invoke而非stream，能明确停在断点处
graph.invoke(initial_input, thread)

# 3. 查询当前状态，确认断点位置
print("\n===== 查看断点状态 =====")
state = graph.get_state(thread)
# 打印当前待执行的节点（应该是["tools"]，说明停在tools前）
print(f"待执行节点: {state.next}")
# 打印当前对话历史（能看到助手生成了multiply工具调用）
print(f"最新消息: {state.values['messages'][-1]}")

# 4. 手动确认后，恢复执行tools节点
user_confirm = input("\n是否执行tools节点？(y/n): ")
if user_confirm.lower() == "y":
    print("\n===== 第二步：恢复执行tools节点 =====")
    # 恢复执行（跳过断点，执行tools节点）y
    for event in graph.stream(None, thread, stream_mode="values"):
        print("执行结果:", event['messages'][-1])
else:
    print("取消执行，停在断点处")