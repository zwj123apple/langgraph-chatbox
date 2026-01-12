"""
LangGraph 智能体系统 - agent.py
集成 Web查询、天气查询、MySQL数据库操作、Python代码解释器（支持数据清洗和可视化）
使用阿里 Qwen-Plus 模型
"""

import os
from typing import Annotated, Sequence, TypedDict
import operator
import requests
import base64
from io import BytesIO
from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langsmith import traceable
import langsmith
langsmith.debug = True  # 开启调试，确保追踪生效

# ==================== 配置 ====================

# MySQL配置
MYSQL_CONFIG = {
    'host': os.getenv("MYSQL_HOST", "localhost"),
    'port': int(os.getenv("MYSQL_PORT", "3306")),
    'user': os.getenv("MYSQL_USER", "root"),
    'password': os.getenv("MYSQL_PASSWORD", ""),
    'database': os.getenv("MYSQL_DATABASE", "test_db"),
}

# ==================== 定义工具 ====================

# Tavily Search (更强大的搜索工具)
tavily_search = TavilySearch(
    tavily_api_key=os.getenv("TAVILY_API_KEY"),
    max_results=5,
    search_depth="advanced",
    include_answer=True,
    include_raw_content=False,
    include_images=False,
)

@tool
@traceable(run_type="tool", name="web_search")
def web_search(query: str) -> str:
    """搜索网络信息，获取实时数据和最新资讯（备用搜索工具）"""
    try:
        url = "https://api.duckduckgo.com/"
        params = {"q": query, "format": "json", "no_html": 1}
        response = requests.get(url, params=params, timeout=10)
        data = response.json()

        result = []
        if data.get("AbstractText"):
            result.append(f"摘要: {data['AbstractText']}")

        if data.get("RelatedTopics"):
            result.append("\n相关话题:")
            for i, topic in enumerate(data["RelatedTopics"][:3], 1):
                if isinstance(topic, dict) and "Text" in topic:
                    result.append(f"{i}. {topic['Text']}")

        return "\n".join(result) if result else "未找到相关信息"
    except Exception as e:
        return f"搜索失败: {str(e)}"


@tool
@traceable(run_type="tool", name="get_weather")
def get_weather(city: str) -> str:
    """查询指定城市的天气信息"""
    try:
        url = f"https://wttr.in/{city}?format=j1"
        response = requests.get(url, timeout=10)
        data = response.json()

        current = data["current_condition"][0]
        weather_info = f"""
城市: {city}
温度: {current['temp_C']}°C
天气: {current['weatherDesc'][0]['value']}
湿度: {current['humidity']}%
风速: {current['windspeedKmph']} km/h
体感温度: {current['FeelsLikeC']}°C
        """
        return weather_info.strip()
    except Exception as e:
        return f"天气查询失败: {str(e)}"

@tool
@traceable(run_type="tool", name="query_mysql")
def query_mysql(sql_query: str) -> str:
    """
    执行MySQL查询并返回结果
    支持 SELECT 查询，返回格式化的表格数据
    示例: SELECT * FROM users WHERE age > 25
    """
    try:
        import pymysql

        connection = pymysql.connect(**MYSQL_CONFIG)
        cursor = connection.cursor()

        if not sql_query.strip().upper().startswith('SELECT'):
            return "错误: 仅支持 SELECT 查询以确保数据安全"

        cursor.execute(sql_query)
        results = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]

        if not results:
            return "查询结果为空"

        output = []
        output.append(f"列名: {' | '.join(columns)}")
        output.append("-" * 80)

        for row in results:
            output.append(" | ".join(str(val) for val in row))

        output.append(f"\n总共 {len(results)} 条记录")

        cursor.close()
        connection.close()

        return "\n".join(output)
    except Exception as e:
        return f"MySQL查询失败: {str(e)}"


@tool
@traceable(run_type="tool", name="show_mysql_tables")
def show_mysql_tables() -> str:
    """显示MySQL数据库中的所有表和表结构"""
    try:
        import pymysql

        connection = pymysql.connect(**MYSQL_CONFIG)
        cursor = connection.cursor()

        cursor.execute("SHOW TABLES")
        tables = cursor.fetchall()

        if not tables:
            return "数据库中没有表"

        output = [f"数据库: {MYSQL_CONFIG['database']}\n"]

        for (table_name,) in tables:
            output.append(f"\n表名: {table_name}")
            output.append("-" * 60)

            cursor.execute(f"DESCRIBE {table_name}")
            columns = cursor.fetchall()

            for col in columns:
                output.append(f"  {col[0]} ({col[1]}) {'NULL' if col[2] == 'YES' else 'NOT NULL'}")

            cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
            count = cursor.fetchone()[0]
            output.append(f"  总记录数: {count}")

        cursor.close()
        connection.close()

        return "\n".join(output)
    except Exception as e:
        return f"获取表信息失败: {str(e)}"


@tool
@traceable(run_type="tool", name="python_data_processor")
def python_data_processor(code: str) -> str:
    """
    执行Python代码进行数据清洗和可视化
    支持的库: pandas, numpy, matplotlib, seaborn

    代码执行后会自动保存图表为Base64编码的图片
    """
    try:
        import sys
        from io import StringIO
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import pandas as pd
        import numpy as np
        import seaborn as sns

        safe_globals = {
            "__builtins__": {
                "abs": abs, "round": round, "min": min, "max": max,
                "sum": sum, "len": len, "range": range, "list": list,
                "dict": dict, "str": str, "int": int, "float": float,
                "print": print, "sorted": sorted, "enumerate": enumerate,
                "zip": zip, "map": map, "filter": filter,
            },
            "pd": pd, "np": np, "plt": plt, "sns": sns,
            "DataFrame": pd.DataFrame, "Series": pd.Series,
        }

        old_stdout = sys.stdout
        sys.stdout = captured_output = StringIO()

        exec(code, safe_globals)

        sys.stdout = old_stdout
        text_output = captured_output.getvalue()

        charts = []
        for i in plt.get_fignums():
            fig = plt.figure(i)
            buf = BytesIO()
            fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
            buf.seek(0)
            img_base64 = base64.b64encode(buf.read()).decode('utf-8')
            charts.append(f"[图表{i}] data:image/png;base64,{img_base64}")
            plt.close(fig)

        result = []
        if text_output:
            result.append("=== 执行输出 ===")
            result.append(text_output)

        if charts:
            result.append("\n=== 生成的图表 ===")
            result.extend(charts)

        if not result:
            result.append("代码执行成功，无输出")

        return "\n".join(result)

    except Exception as e:
        import traceback
        return f"代码执行错误:\n{traceback.format_exc()}"


# ==================== 状态定义 ====================

class AgentState(TypedDict):
    """Agent 状态定义"""
    messages: Annotated[Sequence[BaseMessage], operator.add]


# ==================== 创建模型 ====================

def create_qwen_model():
    """创建 Qwen-Plus 模型实例"""
    return ChatOpenAI(
        model="qwen-plus",
        openai_api_key=os.getenv("DASHSCOPE_API_KEY"),
        openai_api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature=0.7,
    )


# ==================== 图节点定义 ====================

tools = [
    tavily_search,  # Tavily 搜索（主要搜索工具）
    web_search,  # DuckDuckGo 搜索（备用）
    get_weather,
    query_mysql,
    show_mysql_tables,
    python_data_processor
]


def should_continue(state: AgentState):
    """判断是否继续执行工具"""
    messages = state["messages"]
    last_message = messages[-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END

@traceable(run_type="llm", name="Qwen_Plus_Call")
def call_model(state: AgentState):
    """调用模型生成响应"""
    messages = state["messages"]
    model = create_qwen_model()
    model_with_tools = model.bind_tools(tools)
    response = model_with_tools.invoke(messages)
    return {"messages": [response]}


# ==================== 构建图 ====================
@traceable(run_type="agent", name="LangGraph_Qwen_Agent")
def create_graph():
    """创建 LangGraph 智能体图"""
    workflow = StateGraph(AgentState)

    workflow.add_node("agent", call_model)
    workflow.add_node("tools", ToolNode(tools))

    workflow.add_edge(START, "agent")

    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            END: END
        }
    )

    workflow.add_edge("tools", "agent")

    if os.getenv("LANGGRAPH_ENV") == "local":
        import sqlite3
        from langgraph.checkpoint.sqlite import SqliteSaver
        conn = sqlite3.connect("test.db", check_same_thread=False)
        checkpointer = SqliteSaver(conn)
        return workflow.compile(checkpointer=checkpointer)
    else:
        # 发布到平台，不提供自定义 checkpointer
        return workflow.compile()


# ==================== 导出图（LangGraph Platform 需要）====================

graph = create_graph()

# ==================== 本地测试 ====================

if __name__ == "__main__":
    os.environ["LANGGRAPH_ENV"] = "local"  # 本地模式
    print("=" * 60)
    print("LangGraph 智能体系统 - 本地测试")
    print("=" * 60)
    agent = create_graph()
    config = {"configurable": {"thread_id": "test-1"}}

    while True:
        user_input = input("\n你: ").strip()

        if user_input.lower() in ['quit', 'exit', '退出']:
            print("再见！")
            break

        if not user_input:
            continue

        try:
            result = agent.invoke(
                {"messages": [HumanMessage(content=user_input)]},
                config=config
            )

            final_message = result["messages"][-1]
            print(f"\n智能体: {final_message.content}")
        except Exception as e:
            print(f"\n错误: {str(e)}")