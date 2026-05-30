"""FastAPI REST interface for the Math Agent.

Run with:
    uvicorn math_agent.api:app --reload
"""

from __future__ import annotations

from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .integration.agent import MathAgent

app = FastAPI(title="Mathematical Intelligence System", version="1.0.0")
agent = MathAgent()


class SolveRequest(BaseModel):
    query: str
    mode: Optional[str] = None


class ExprRequest(BaseModel):
    expression: str
    symbol: str = "x"
    order: int = 1


class IntegralRequest(BaseModel):
    expression: str
    symbol: str = "x"
    lower: Optional[float] = None
    upper: Optional[float] = None


class OrbitRequest(BaseModel):
    radius: float


class HohmannRequest(BaseModel):
    r1: float
    r2: float


class RSARequest(BaseModel):
    text: str
    bits: int = 256


@app.get("/")
def root() -> dict:
    return {"agent": "Mathematical Intelligence System", "version": "1.0.0", "status": "online"}


@app.post("/solve")
def solve(req: SolveRequest) -> dict:
    if req.mode:
        agent.set_mode(req.mode)
    return {"result": agent.solve(req.query), "routing": agent.classify(req.query)}


@app.post("/calculus/derivative")
def derivative(req: ExprRequest) -> dict:
    try:
        return {"derivative": agent.calculus.derivative(req.expression, req.symbol, req.order)}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/calculus/integral")
def integral(req: IntegralRequest) -> dict:
    try:
        return {"integral": agent.calculus.integral(req.expression, req.symbol, req.lower, req.upper)}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/orbit/velocity")
def orbit_velocity(req: OrbitRequest) -> dict:
    return {"orbital_velocity_m_s": agent.orbital.orbital_velocity(req.radius)}


@app.post("/orbit/hohmann")
def orbit_hohmann(req: HohmannRequest) -> dict:
    return agent.orbital.hohmann_transfer(req.r1, req.r2)


@app.post("/rsa/demo")
def rsa_demo(req: RSARequest) -> dict:
    keys = agent.rsa.generate_keys(bits=req.bits)
    cipher: List[int] = agent.rsa.encrypt_text(req.text, keys.public)
    recovered = agent.rsa.decrypt_text(cipher, keys.private)
    return {"public_key": keys.public, "cipher": cipher, "recovered": recovered}
