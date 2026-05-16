from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Any, Dict, List, Optional
from datetime import datetime
import re
import itertools

app = FastAPI(title="企业售后工单智能处理 MVP", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== Demo 数据 ====================
CUSTOMERS = {
    "C1001": {"customer_id": "C1001", "name": "张三", "phone": "13800000001", "city": "上海"},
    "C1002": {"customer_id": "C1002", "name": "李四", "phone": "13800000002", "city": "北京"},
    "C1003": {"customer_id": "C1003", "name": "王五", "phone": "13800000003", "city": "深圳"},
}
ORDERS = {
    "O9001": {"order_id": "O9001", "customer_id": "C1001", "item_name": "家用洗衣机", "status": "delivered", "payment_status": "paid"},
    "O9002": {"order_id": "O9002", "customer_id": "C1002", "item_name": "冰箱", "status": "delivered", "payment_status": "paid"},
    "O9003": {"order_id": "O9003", "customer_id": "C1003", "item_name": "电视机", "status": "shipped", "payment_status": "paid"},
}
DEVICES = {
    "SN-WM-001": {"device_sn": "SN-WM-001", "order_id": "O9001", "model": "XWash-10KG", "status": "in_warranty", "last_service": "2025-07-10"},
    "SN-FR-002": {"device_sn": "SN-FR-002", "order_id": "O9002", "model": "CoolMaster-500", "status": "in_warranty", "last_service": "2025-07-12"},
    "SN-TV-003": {"device_sn": "SN-TV-003", "order_id": "O9003", "model": "VisionPro-55", "status": "out_of_stock", "last_service": "2025-06-30"},
}
KB_DOCS = [
    {"doc_id": "KB-001", "title": "洗衣机不排水处理方案", "content": "检查排水管是否弯折堵塞；确认滤网是否堵塞；如仍不排水，建议重启设备并联系售后上门检修。", "tags": ["洗衣机","不排水","故障"]},
    {"doc_id": "KB-002", "title": "冰箱不制冷处理方案", "content": "检查电源是否接通，温控档位是否正确；门封是否闭合；如压缩机异常或持续不制冷，请转人工维修。", "tags": ["冰箱","不制冷","故障"]},
    {"doc_id": "KB-003", "title": "电视机无信号处理方案", "content": "检查信号源是否选择正确；HDMI线是否松动；机顶盒是否正常；若仍无信号，请提供报错截图。", "tags": ["电视","无信号","故障"]},
    {"doc_id": "KB-004", "title": "售后保修政策", "content": "整机保修1年，主要部件保修3年。人为损坏、私拆、进水、暴力使用不在保修范围内。", "tags": ["保修","政策"]},
    {"doc_id": "KB-005", "title": "退换货处理规则", "content": "未拆封且7天内可申请退货；15天内出现质量问题可申请换货；需要订单号、设备序列号和问题照片。", "tags": ["退货","换货","投诉"]},
    {"doc_id": "KB-006", "title": "设备异响处理方案", "content": "轻微运行噪音可能属于正常现象；若出现明显撞击声、持续异响或伴随冒烟，请立即停机并转人工。", "tags": ["异响","噪音","安全"]},
    {"doc_id": "KB-007", "title": "无法开机排查步骤", "content": "确认插座供电正常；检查电源线和开关；尝试断电重启；若仍无法开机，建议上门检测电源板。", "tags": ["无法开机","故障"]},
]

# ==================== 工单存储 ====================
TICKETS: Dict[int, Dict[str, Any]] = {}
TICKET_SEQ = itertools.count(1)

# ==================== 模型 ====================
class TicketInput(BaseModel):
    customer_id: Optional[str] = None
    order_id: Optional[str] = None
    device_sn: Optional[str] = None
    content: str

class IntentResult(BaseModel):
    intent: str
    confidence: float
    reason: str

class RetrievalItem(BaseModel):
    doc_id: str
    title: str
    content: str
    tags: List[str]
    score: float

class ToolData(BaseModel):
    customer: Optional[Dict[str, Any]] = None
    order: Optional[Dict[str, Any]] = None
    device: Optional[Dict[str, Any]] = None

class RouteDecision(BaseModel):
    need_human: bool
    department: str
    priority: str
    reason: str

# ==================== Agent 逻辑 ====================
CONSULT_PATTERNS = ["怎么","如何","请问","咨询","使用","说明","保修","发票","安装","操作","什么时候","多久","是否","规则","退换","换货","退货"]
FAULT_PATTERNS = ["故障","坏了","不能","无法","不行","不工作","报错","异常","不亮","漏水","不制冷","不排水","不开机","没反应","异响","噪音","卡住","黑屏","闪屏"]
COMPLAINT_PATTERNS = ["投诉","生气","差","太差","不满意","失望","拖延","没人管","一直","赔偿","态度","敷衍","垃圾","退钱","维权"]
SAFETY_PATTERNS = ["冒烟","起火","漏电","爆炸","烧焦","异味","发烫严重"]

def normalize_text(text): return re.sub(r'\s+', '', text.lower())
def bigrams(text): text = normalize_text(text); return [text[i:i+2] for i in range(len(text)-1)] if len(text)>1 else [text]
def jaccard_score(a,b): sa,sb=set(bigrams(a)),set(bigrams(b)); return len(sa&sb)/len(sa|sb) if sa or sb else 0.0

class IntentAgent:
    def analyze(self, content):
        text = content
        c = sum(text.count(p) for p in COMPLAINT_PATTERNS)
        f = sum(text.count(p) for p in FAULT_PATTERNS)
        q = sum(text.count(p) for p in CONSULT_PATTERNS)
        if c>0 and c>=f: return IntentResult(intent="complaint", confidence=min(0.95,0.65+0.08*c), reason="识别投诉关键词")
        if f>0: return IntentResult(intent="fault", confidence=min(0.95,0.6+0.08*f), reason="识别故障关键词")
        if q>0: return IntentResult(intent="consultation", confidence=min(0.9,0.58+0.06*q), reason="识别咨询关键词")
        return IntentResult(intent="consultation", confidence=0.52, reason="默认咨询")

class RetrievalAgent:
    def retrieve(self, query, top_k=3):
        scored = []
        for d in KB_DOCS:
            s = jaccard_score(query, f"{d['title']} {' '.join(d['tags'])} {d['content']}")
            scored.append((s, d))
        scored.sort(reverse=True, key=lambda x:x[0])
        return [RetrievalItem(doc_id=d["doc_id"], title=d["title"], content=d["content"], tags=d["tags"], score=round(s,4)) for s,d in scored[:top_k]]

class ToolAgent:
    def lookup(self, cid, oid, sn):
        c = CUSTOMERS.get(cid)
        o = ORDERS.get(oid)
        d = DEVICES.get(sn)
        if not c and o: c = CUSTOMERS.get(o["customer_id"])
        if not d and oid:
            for dev in DEVICES.values():
                if dev["order_id"] == oid:
                    d = dev
                    break
        return ToolData(customer=c, order=o, device=d)

class RoutingAgent:
    def decide(self, intent, retrieval, tool, content):
        if any(p in content for p in SAFETY_PATTERNS):
            return RouteDecision(need_human=True, department="安全应急", priority="P0", reason="安全风险")
        if intent.intent == "complaint":
            return RouteDecision(need_human=True, department="投诉处理", priority="P1", reason="投诉单")
        if intent.intent == "fault":
            if not tool.device or (retrieval and retrieval[0].score < 0.15):
                return RouteDecision(need_human=True, department="技术支持", priority="P2", reason="故障需人工")
        return RouteDecision(need_human=False, department="自动处理", priority="P3", reason="可自动回复")

class ResponseAgent:
    def generate(self, intent, retrieval, tool, route):
        lines = ["您好，已收到您的工单，智能系统已处理完成。"]
        lines.append(f"意图：{intent.intent} ({intent.confidence:.2f})")
        if tool.customer: lines.append(f"客户：{tool.customer['name']} {tool.customer['city']}")
        if tool.order: lines.append(f"订单：{tool.order['order_id']} {tool.order['item_name']}")
        if tool.device: lines.append(f"设备：{tool.device['device_sn']} {tool.device['model']}")
        if retrieval:
            top = retrieval[0]
            lines.append(f"\n知识库匹配：{top.title}（相似度{top.score:.2f}）")
            lines.append(f"方案：{top.content}")
        if route.need_human:
            lines.append(f"\n已转【{route.department}】，优先级{route.priority}")
            lines.append(f"原因：{route.reason}")
        return "\n".join(lines)

# ==================== 编排器 ====================
class Orchestrator:
    def __init__(self):
        self.intent = IntentAgent()
        self.retrieval = RetrievalAgent()
        self.tool = ToolAgent()
        self.route = RoutingAgent()
        self.resp = ResponseAgent()
    def process(self, req: TicketInput):
        intent = self.intent.analyze(req.content)
        retrieval = self.retrieval.retrieve(req.content)
        tool = self.tool.lookup(req.customer_id, req.order_id, req.device_sn)
        route = self.route.decide(intent, retrieval, tool, req.content)
        response = self.resp.generate(intent, retrieval, tool, route)
        tid = next(TICKET_SEQ)
        TICKETS[tid] = {
            "ticket_id": tid,
            "customer_id": req.customer_id,
            "order_id": req.order_id,
            "device_sn": req.device_sn,
            "content": req.content,
            "intent": intent.intent,
            "confidence": intent.confidence,
            "need_human": route.need_human,
            "dept": route.department,
            "response": response,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        return {
            "ticket_id": tid,
            "intent": intent,
            "retrieval": retrieval,
            "tool_data": tool,
            "route": route,
            "response": response
        }

orc = Orchestrator()

# ==================== API ====================
@app.get("/")
def health(): return {"status":"ok"}

@app.post("/api/ticket")
def api_ticket(req: TicketInput):
    return orc.process(req)

@app.get("/api/tickets")
def api_tickets():
    return list(TICKETS.values())