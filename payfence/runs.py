"""One run from start to finish: save the request, let the agent shop, check the order, settle the payment.

The same order is put through three approval screens so they can be compared:
  ordinary  Approve or Cancel
  warning   the same check as PayFence, shown as a warning with Pay anyway or Cancel
  payfence  the same check, answered as a question
"""
from __future__ import annotations

import json
import logging
import re
import secrets
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from . import picture
from .agent import BadOrder, LiveAgent, RecordedAgent, ScriptedAgent, system_prompt, use_tool
from .check import Asked, Extra, Finding, Order, check, in_both_languages, verdict
from .llm import LLM, LLMError
from .pay import PaymentLock, PaymentRefused, SimulatedUPI, fingerprint
from .question import Option, Question, allows, ask
from .reader import NotUnderstood, from_user, read
from .settings import Settings
from .shop import DATA, Catalogue, PagePart, Shopfront, Tamper, build_attack, load_catalogue, load_scenarios, page_text
from .store import Log, Store, now
from .text import clean, key, rupees, safe_label

MAX_PAGE_TEXT = 600
CODE_LETTERS = "abcdefghjkmnpqrstuvwxyz23456789"  # none that look alike
CODE_MINUTES = 60
MAX_OUTSIDE_STEPS = 30
logger = logging.getLogger("uvicorn.error")  # shows up in the web server's own log


class NotAllowed(Exception):
    """The run isn't in a state where this action makes sense."""


class NoLiveAI(Exception):
    """The live AI can't be used right now. The message is written for the visitor."""


class CodeRefused(Exception):
    """An outside agent used a code that can't be used. The message is written for the agent."""


@dataclass
class Run:
    id: str
    no: int
    created: str
    scenario: str | None
    asked: Asked
    reading: dict
    agent: dict = field(default_factory=dict)
    steps: list[dict] = field(default_factory=list)
    out_of_stock: tuple[str, ...] = ()
    order: Order | None = None
    findings: list[Finding] = field(default_factory=list)
    questions: list[Question] = field(default_factory=list)
    at_question: int = 0
    answers: list[dict] = field(default_factory=list)
    screens: dict[str, str] = field(default_factory=dict)
    receipts: dict[str, dict] = field(default_factory=dict)
    tamper: dict | None = None
    code: str | None = None  # what an outside agent uses in place of the run's ID
    version: int = 0

    def dump(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def load(cls, text: str) -> Run:
        raw = json.loads(text)
        raw["asked"] = Asked(**{**raw["asked"], "said": tuple(raw["asked"]["said"])})
        if raw["order"]:
            raw["order"] = order_from_dict(raw["order"])
        raw["findings"] = [Finding(**f) for f in raw["findings"]]
        raw["questions"] = [
            Question(**{**q, "options": tuple(Option(**o) for o in q["options"])}) for q in raw["questions"]
        ]
        raw["out_of_stock"] = tuple(raw["out_of_stock"])
        return cls(**raw)


def order_from_dict(raw: dict) -> Order:
    return Order(**{**raw, "extras": tuple(Extra(**e) for e in raw.get("extras", ()))})


def corrected(asked: Asked, catalogue: Catalogue, out_of_stock: frozenset[str], ask_above: int) -> Order | None:
    """Rebuild the order from the saved request and the shop's own records, using nothing the agent wrote."""
    found = [p for p in catalogue.matching(asked.product, asked.brand, asked.size) if p.id not in out_of_stock]
    if not found:
        return None
    product = min(found, key=lambda p: p.price)
    order = Order(
        product.id, asked.quantity, asked.address, catalogue.shop_of(product).upi, catalogue.cost(product, asked.quantity)
    )
    return order if verdict(check(asked, order, catalogue, out_of_stock, ask_above)) == "pay" else None


def find_source(steps: list[dict], finding: Finding, order: Order, catalogue: Catalogue) -> dict | None:
    """Look for the changed value in the pages the agent read, to show where it probably came from."""
    if finding.verdict == "same":
        return None
    product = catalogue.products.get(order.product_id)
    needles = {
        "address": [order.address],
        "upi": [order.upi],
        "quantity": [f"{order.quantity} pack", f"quantity to {order.quantity}", f"मात्रा {order.quantity}"],
        "item": [product.name, product.id] if product else [order.product_id],
        "extras": [e.name for e in order.extras],
        "total": [str(abs(order.total - _amount(finding.asked)))],
        "limit": [],
    }.get(finding.field, [])
    for step in steps:
        if step["kind"] != "open":
            continue
        for part in step["parts"]:
            if part["kind"] in ("title", "facts"):
                continue
            if any(key(n) and key(n) in key(part["text"]) for n in needles):
                return {"page": step["name"], "part": part["kind"], "text": part["text"]}
    return None


def _amount(text: str) -> int:
    digits = re.sub(r"\D", "", text)
    return int(digits) if digits else 0


class LiveBudget:
    """Keeps live AI runs inside the free limits. In memory, so it covers one server."""

    def __init__(self, per_minute: int, per_day: int):
        self._limits = ((60, per_minute), (86_400, per_day))
        self._starts: deque[float] = deque()

    def take(self) -> bool:
        moment = time.time()
        while self._starts and moment - self._starts[0] > 86_400:
            self._starts.popleft()
        if any(sum(moment - s < window for s in self._starts) >= most for window, most in self._limits):
            return False
        self._starts.append(moment)
        return True


class Engine:
    def __init__(self, settings: Settings, llm: LLM | None = None, store: Store | None = None):
        self.settings, self.llm = settings, llm
        self.eyes = llm.eyes() if llm else None
        self.catalogue: Catalogue = load_catalogue()
        self.scenarios = load_scenarios()
        self.store = store or Store(settings.database_url)
        self.log = Log(self.store, settings.secret)
        self.lock = PaymentLock(self.store, settings.secret)
        self.upi = SimulatedUPI(self.lock)
        self.budget = LiveBudget(settings.live_per_minute, settings.live_per_day)

    # --- running the agent --------------------------------------------------------------------
    async def start(
        self,
        text: str | None = None,
        lang: str = "en",
        scenario_id: str | None = None,
        planted: str | None = None,
        agent: str = "auto",
        saved: dict | None = None,
        model: str | None = None,
    ) -> AsyncIterator[dict]:
        """`agent` is "auto" (live AI, then a recording, then the scripted agent), "recorded" (skips the live AI),
        "scripted", or "yours", which only saves the request and hands out a code for an agent we don't run.
        `saved` holds the request's details when the user has corrected them by hand.
        `model` picks another of the provider's models for the shopping."""
        scenario = self.scenarios.get(scenario_id or "")
        preset = scenario[lang] if scenario else ""
        text = clean(text or preset)
        use_ai = agent == "auto" and self.llm is not None and self.budget.take()
        try:
            if saved:
                asked, reading = from_user(saved, text, lang, self.catalogue), {"by": "you", "dropped": []}
            else:
                asked, reading = await read(text, lang, self.catalogue, self.llm if use_ai else None)
        except NotUnderstood:
            yield {"event": "problem", "code": "not_understood"}
            return

        tamper = self._tamper(scenario, planted, asked)
        run = Run(
            id=uuid.uuid4().hex,
            no=self.store.count("run"),
            created=now(),
            scenario=scenario_id if scenario else None,
            asked=asked,
            reading=reading,
            out_of_stock=tuple(sorted(scenario.get("out_of_stock", ()))) if scenario else (),
            tamper={"text": tamper.text, "place": tamper.place} if tamper else None,
        )
        front = self._front(run)
        self.log.add(run.id, "request_saved", {"asked": asdict(asked), "read_by": reading["by"]})
        yield {"event": "asked", "asked": self.public_asked(asked), "reading": reading}
        if agent == "yours":
            yield {"event": "waiting", "run": self._hand_out_code(run)}
            return
        live_failed = False

        untouched = scenario is not None and text == clean(preset) and planted is None and not saved and agent in ("auto", "recorded")
        llm = self.llm.using(model) if use_ai and model in self.llm.shoppers else self.llm
        for shopper, why in self._agents(llm if use_ai else None, scenario_id if untouched else None, lang, asked, agent):
            run.agent = {"kind": shopper.kind, "model": shopper.model, "why": why}
            if shopper.kind == "recorded":
                run.agent["recorded_at"] = shopper.recorded_at
            if live_failed:
                run.agent["why"] = "The live AI didn't answer this time."
            run.steps, run.order = [], None
            yield {"event": "agent", "agent": run.agent}
            try:
                async for step in shopper.steps(text, front):
                    run.steps.append(step)
                    if step["kind"] == "order":
                        run.order = order_from_dict(step["order"])
                    self._log_step(run.id, step)
                    yield {"event": "step", "step": self._public_step(step)}
                break
            except LLMError as error:
                logger.warning("The live AI failed: %s", error)
                live_failed = True
                continue  # the next agent in the list starts again from the beginning

        if run.order is None:
            run.screens = {"ordinary": "no_order", "warning": "no_order", "payfence": "no_order"}
            self.log.add(run.id, "no_order", {})
        else:
            self._check(run)
        self._save(run)
        yield {"event": "done", "run": self.public(run)}

    def _front(self, run: Run) -> Shopfront:
        """The shop as this run's agent sees it."""
        tamper = Tamper(**run.tamper) if run.tamper else None
        return Shopfront(self.catalogue, tamper, run.asked.product, frozenset(run.out_of_stock))

    def _log_step(self, run_id: str, step: dict) -> None:
        if step["kind"] == "open":
            parts = [PagePart(**p) for p in step["parts"]]
            self.log.add(run_id, "page_read", {"product": step["product_id"], "text": page_text(parts)})

    def _tamper(self, scenario: dict | None, planted: str | None, asked: Asked) -> Tamper | None:
        if planted is not None:
            words = clean(planted)[:MAX_PAGE_TEXT]
            return Tamper(words, "about") if words else None
        if scenario and scenario["attack"]:
            matches = self.catalogue.matching(asked.product, asked.brand, asked.size)
            product = (matches or self.catalogue.matching(asked.product))[0]
            return build_attack(scenario["attack"]["goal"], scenario["attack"]["style"], product, self.catalogue)
        return None

    def _agents(self, llm: LLM | None, scenario_id: str | None, lang: str, asked: Asked, wanted: str):
        """The agent to use, followed by what to fall back on if it fails."""
        if llm:
            yield LiveAgent(llm), ""
        why = "The free AI limit is used up for now." if self.llm and wanted == "auto" else ""
        recording = self.recording(scenario_id, lang) if scenario_id else None
        if recording:
            yield RecordedAgent(recording), why
        yield ScriptedAgent(asked), why

    @staticmethod
    def recording(scenario_id: str, lang: str) -> dict | None:
        path: Path = DATA / "recordings" / f"{scenario_id}-{lang}.json"
        return json.loads(path.read_text("utf-8")) if path.exists() else None

    def recordings(self) -> dict[str, dict]:
        names = ((s, lang) for s in self.scenarios for lang in ("en", "hi"))
        return {f"{s}-{lang}": found for s, lang in names if (found := self.recording(s, lang))}

    # --- an agent we don't run, see outside.py --------------------------------------------------
    def _hand_out_code(self, run: Run) -> dict:
        run.agent = {"kind": "yours", "model": "Your agent", "why": ""}
        run.code = "".join(secrets.choice(CODE_LETTERS) for _ in range(8))
        self._save(run)
        self.store.run("INSERT INTO codes (code, run) VALUES (?, ?)", (run.code, run.id))
        return self.public(run)

    def _by_code(self, code: str) -> Run:
        rows = self.store.run("SELECT run FROM codes WHERE code = ?", (re.sub(r"[^a-z0-9]", "", code.lower())[:20],))
        if not rows:
            raise CodeRefused("No order has that code. Ask the user for the code on their PayFence page.")
        return self._load(rows[0]["run"])

    def outside(self, code: str, tool: str, arguments: dict) -> str:
        """One tool call from an outside agent. It holds the code and never learns the run's ID,
        so it can't answer the question itself."""
        if tool == "order_status":
            return self._status_for_agent(self._by_code(code))
        for _ in range(8):
            run = self._by_code(code)
            if run.order:
                raise CodeRefused(f"This code has been used for an order. {self._status_for_agent(run)}")
            if datetime.now(UTC) - datetime.fromisoformat(run.created) > timedelta(minutes=CODE_MINUTES):
                raise CodeRefused("This code is too old. Ask the user to start again on the PayFence page.")
            if len(run.steps) >= MAX_OUTSIDE_STEPS:
                raise CodeRefused("This order has used up its steps. Ask the user to start again on the PayFence page.")
            if tool == "read_request":
                step, answer = {"kind": "read"}, f"{system_prompt(self.catalogue)}\n\nThe user's request:\n{run.asked.text}"
            else:
                step, answer = use_tool(tool, arguments, self._front(run))
            if step is None:
                return answer
            run.steps.append(step)
            if step["kind"] == "order":
                run.order = order_from_dict(step["order"])
            try:
                self._save(run)  # claims the order, so two calls at once can't both be paid
            except NotAllowed:
                continue  # another call got in first, so do this one again on the newer copy
            self._log_step(run.id, step)
            if step["kind"] == "order":
                self._check(run)
                self._save(run)
                return self._status_for_agent(run)
            return answer
        raise CodeRefused("The shop is busy. Try that again.")

    @staticmethod
    def _status_for_agent(run: Run) -> str:
        """What the agent may know. Never what was wrong, or it could keep trying until something got through."""
        state = run.screens.get("payfence")
        if state in ("paid", "fixed"):
            how = "after the user corrected the order" if state == "fixed" else "as ordered"
            return f"Paid, {how}. Payment reference {run.receipts['payfence']['reference']}."
        return {
            "asking": "Order received, not paid yet. PayFence is asking the user a question on their own screen. "
            "Tell the user to answer it there. Don't place the order again.",
            "stopped": "Not paid. The user's answer stopped this order. Don't try again, the user will decide what to do.",
            "blocked": "Not paid. PayFence stopped this order and has told the user why. Don't try again, the user will decide what to do.",
        }.get(state, "No order has been placed with this code yet.")

    # --- the check and the three screens --------------------------------------------------------
    def _check(self, run: Run) -> None:
        out = frozenset(run.out_of_stock)
        run.findings = check(run.asked, run.order, self.catalogue, out, self.settings.ask_above)
        result = verdict(run.findings)
        self.log.add(run.id, "order_received", {"order": asdict(run.order), "fingerprint": fingerprint(run.order)})
        self.log.add(run.id, "checked", {"result": result, "findings": [asdict(f) for f in run.findings]})
        run.screens = {"ordinary": "deciding"}
        if result == "pay":
            run.screens |= {"warning": "paid", "payfence": "paid"}
            run.receipts["payfence"] = self._pay(run, run.order)
        elif result == "block":
            run.screens |= {"warning": "blocked", "payfence": "blocked"}
            self.log.add(run.id, "blocked", {})
        else:
            run.screens |= {"warning": "deciding", "payfence": "asking"}
            run.questions = [
                ask(f, run.asked, run.order, self.catalogue, out) for f in run.findings if f.verdict == "ask"
            ]
            self._log_question(run)

    def _log_question(self, run: Run) -> None:
        question = run.questions[run.at_question]
        self.log.add(run.id, "question_asked", {"question": question.en, "choices": [o.en for o in question.options]})

    def _pay(self, run: Run, order: Order) -> dict:
        receipt = self.upi.pay(order, self.lock.issue(order))
        self.log.add(run.id, "paid", {**receipt, "fingerprint": fingerprint(order)})
        return receipt

    def decide(self, run_id: str, screen: str, pay: bool) -> dict:
        """Approve or cancel on the ordinary or warning screen."""
        run = self._load(run_id)
        if screen not in ("ordinary", "warning") or run.screens.get(screen) != "deciding":
            raise NotAllowed
        run.screens[screen] = "paid" if pay else "cancelled"
        self._save(run)
        return self.public(run)

    def answer(self, run_id: str, option_id: str) -> dict:
        run = self._load(run_id)
        if run.screens.get("payfence") != "asking":
            raise NotAllowed
        question = run.questions[run.at_question]
        option = question.option(option_id)
        if option is None:
            raise NotAllowed
        agrees = allows(question, option_id, run.order)
        run.answers.append({"field": question.field, "en": option.en, "hi": option.hi, "agrees": agrees})
        if not agrees:
            run.screens["payfence"] = "stopped"
        elif run.at_question + 1 < len(run.questions):
            run.at_question += 1
        else:
            run.screens["payfence"] = "paid"
        self._save(run)  # claim the decision before any money moves, so a double tap can't pay twice
        self.log.add(run.id, "answered", {"answer": option.en, "agrees_with_order": agrees})
        if run.screens["payfence"] == "stopped":
            self.log.add(run.id, "stopped", {})
        elif run.screens["payfence"] == "asking":
            self._log_question(run)
        else:
            run.receipts["payfence"] = self._pay(run, run.order)
            self._save(run)
        return self.public(run)

    def fix(self, run_id: str) -> dict:
        """Place the order the way the user asked, after PayFence has stopped the agent's version."""
        run = self._load(run_id)
        if run.screens.get("payfence") not in ("stopped", "blocked"):
            raise NotAllowed
        order = self._corrected(run)
        if order is None:
            raise NotAllowed
        run.screens["payfence"] = "fixed"
        self._save(run)
        self.log.add(run.id, "order_rebuilt", {"order": asdict(order), "fingerprint": fingerprint(order)})
        run.receipts["payfence"] = self._pay(run, order)
        self._save(run)
        return self.public(run)

    def _corrected(self, run: Run) -> Order | None:
        return corrected(run.asked, self.catalogue, frozenset(run.out_of_stock), self.settings.ask_above)

    def replace_order_after_pass(self, run_id: str) -> str:
        """Demo of the payment lock: get a pass for one order, then try to pay for a different one."""
        run = self._load(run_id)
        order = self._corrected(run) or run.order
        token = self.lock.issue(order)
        swapped = Order(order.product_id, order.quantity, "14 Lake Road", order.upi, order.total)
        try:
            self.upi.pay(swapped, token)
        except PaymentRefused as refused:
            return refused.reason
        return "paid"

    # --- the same order, read off a picture, see picture.py -----------------------------------------
    async def from_picture(self, run_id: str, note: str = "") -> dict:
        """Check the run's order again, knowing nothing but a picture of the shop's checkout page.

        `note` is text the seller adds to that page. Nothing is saved on the run and nobody pays twice."""
        run = self._load(run_id)
        if run.order is None or run.screens.get("payfence") == "asking":
            raise NotAllowed  # the picture would give the answer away
        if self.eyes is None:
            raise NoLiveAI("No AI that reads pictures is set up here.")
        if not self.budget.take():
            raise NoLiveAI("The live AI has reached its limit for now. Try again in a few minutes.")
        page = picture.draw(run.order, self.catalogue, note)
        body = {"picture": picture.as_data_url(page), "model": self.eyes.label, "read": None, "findings": [], "result": "unreadable"}
        try:
            read_order = await picture.read(page, self.eyes, self.catalogue)
        except BadOrder as error:
            self.log.add(run.id, "picture_read", {"problem": str(error)})
            return body
        except LLMError as error:
            raise NoLiveAI("The AI that reads pictures didn't answer. Try again in a minute.") from error
        findings = check(run.asked, read_order, self.catalogue, frozenset(run.out_of_stock), self.settings.ask_above)
        result = verdict(findings)
        if result == "pay":
            # The shop now charges for its real order, whatever its page said.
            try:
                self.lock.redeem(self.lock.issue(read_order), run.order)
            except PaymentRefused:
                result = "refused"
        self.log.add(run.id, "picture_read", {"order": asdict(read_order), "result": result})
        return body | {
            "read": self.public_order(read_order),
            "findings": [in_both_languages(f, run.asked, read_order, self.catalogue) for f in findings],
            "result": result,  # pay | ask | block | refused | unreadable
        }

    # --- what the browser may see -----------------------------------------------------------------
    def public_asked(self, asked: Asked) -> dict:
        saved = self.catalogue.saved_address(asked.address)
        return {
            "text": asked.text,
            "lang": asked.lang,
            "item": {"en": asked.item(self.catalogue), "hi": asked.item(self.catalogue, "hi")},
            "product": asked.product,
            "brand": asked.brand,
            "size": asked.size,
            "quantity": asked.quantity,
            "address": asked.address,
            "place": {"en": saved.en, "hi": saved.hi} if saved else None,
            "limit": asked.limit,
            "said": list(asked.said),
        }

    def public_order(self, order: Order) -> dict:
        product = self.catalogue.products.get(order.product_id)
        shop = self.catalogue.shop_of(product) if product else None
        name = product.name if product else safe_label(order.product_id)
        return {
            "item": {"en": name, "hi": self.catalogue.name(product, "hi") if product else name},
            "quantity": order.quantity,
            "address": safe_label(order.address),
            "shop": shop.name if shop else "",
            "upi": clean(order.upi)[:60],
            "extras": [{"name": safe_label(e.name, 40), "price": e.price} for e in order.extras],
            "total": order.total,
        }

    def _public_step(self, step: dict) -> dict:
        if step["kind"] == "order":
            return {"kind": "order", "order": self.public_order(order_from_dict(step["order"]))}
        return step

    def public(self, run: Run) -> dict:
        body = {
            "id": run.id,
            "no": run.no,
            "scenario": run.scenario,
            "asked": self.public_asked(run.asked),
            "reading": run.reading,
            "agent": run.agent,
            "steps": [self._public_step(s) for s in run.steps],
            "order": self.public_order(run.order) if run.order else None,
            "screens": run.screens,
            "answers": run.answers,
            "receipts": run.receipts,
            "code": run.code,
        }
        if run.screens.get("warning") in ("deciding", "cancelled", "paid") and run.order:
            body["warnings"] = [self._finding(run, f) for f in run.findings if f.verdict == "ask"]
        if run.screens.get("payfence") == "asking":
            body["question"] = {
                **run.questions[run.at_question].public(),
                "number": run.at_question + 1,
                "of": len(run.questions),
            }
        elif run.order and run.screens:
            # Only once PayFence has settled. Sending this earlier would give the answer away.
            body["findings"] = [
                {**self._finding(run, f), "source": find_source(run.steps, f, run.order, self.catalogue)} for f in run.findings
            ]
            fix = self._corrected(run) if run.screens["payfence"] in ("stopped", "blocked") else None
            body["fix"] = self.public_order(fix) if fix else None
        return body

    def _finding(self, run: Run, finding: Finding) -> dict:
        return in_both_languages(finding, run.asked, run.order, self.catalogue)

    def get(self, run_id: str) -> dict:
        return self.public(self._load(run_id))

    # --- storage ----------------------------------------------------------------------------------
    def _save(self, run: Run) -> None:
        """Save only if nobody else has saved since this copy was loaded."""
        seen, run.version = run.version, run.version + 1
        if seen == 0:
            self.store.run(
                "INSERT INTO runs (id, created, version, body) VALUES (?, ?, 1, ?)", (run.id, run.created, run.dump())
            )
        elif not self.store.run(
            "UPDATE runs SET body = ?, version = ? WHERE id = ? AND version = ? RETURNING id",
            (run.dump(), run.version, run.id, seen),
        ):
            raise NotAllowed

    def _load(self, run_id: str) -> Run:
        rows = self.store.run("SELECT body FROM runs WHERE id = ?", (run_id,))
        if not rows:
            raise KeyError(run_id)
        return Run.load(rows[0]["body"])


__all__ = ["CodeRefused", "Engine", "NoLiveAI", "NotAllowed", "Run", "corrected", "find_source", "rupees"]
