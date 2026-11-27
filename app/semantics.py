"""Rule-based semantic candidates and an auditable commit/revoke ledger."""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import ClassVar

from .scene import (
    SceneDecision,
    SceneOperation,
    SceneState,
    incomplete,
    local_decision,
)


def operation_signature(
    operations: tuple[SceneOperation, ...],
) -> tuple[tuple[str, str, str, str], ...]:
    """Return a stable, order-independent identity for a scene patch."""

    def normalize(value: str) -> str:
        return "".join(value.lower().split()).strip("，,。！？!?；;：:")

    return tuple(
        sorted(
            (
                operation.op,
                normalize(operation.target),
                normalize(operation.field),
                normalize(operation.value),
            )
            for operation in operations
        )
    )


@dataclass
class SemanticTransaction:
    transaction_id: str
    text: str
    segment_ids: tuple[str, ...] = ()
    asr_revision: int = 0
    reason: str = ""
    status: str = "candidate"
    operations: tuple[SceneOperation, ...] = ()
    source: str = "local_candidate"
    operation_signature: tuple[tuple[str, str, str, str], ...] = ()
    unresolved_slots: tuple[str, ...] = ()
    stable_revision_count: int = 0
    stable_since: float | None = None
    created_at: float = field(default_factory=time.time)
    committed_at: float | None = None
    revoked_at: float | None = None
    scene_version_before: int | None = None
    scene_version_after: int | None = None

    def to_dict(self) -> dict:
        value = asdict(self)
        value["operations"] = [asdict(operation) for operation in self.operations]
        return value


@dataclass(frozen=True)
class SemanticInput:
    text: str
    started_at: float
    transaction_id: str
    segment_ids: tuple[str, ...] = ()
    asr_revision: int = 0
    reason: str = ""
    revised_segments: tuple[str, ...] = ()
    preplanned_decision: SceneDecision | None = None
    preplanned_ms: int = 0


class CommitPolicy:
    """Deterministic commit timing; it requires no learned model."""

    terminal_reasons: ClassVar[set[str]] = {
        "final",
        "silence",
        "flush",
        "punctuation",
        "text",
    }

    @classmethod
    def should_plan(cls, text: str, reason: str) -> tuple[bool, str]:
        if not text:
            return False, "empty"
        if incomplete(text):
            return False, "incomplete_clause"
        if reason in cls.terminal_reasons:
            return True, reason
        if reason == "max_wait":
            return True, "complete_clause_timeout"
        return False, "collecting"


class SemanticLedger:
    """Keep semantic provenance and rebuild state after an ASR correction."""

    def __init__(self, baseline: SceneState | None = None) -> None:
        self.baseline = (baseline or SceneState()).clone()
        self.transactions: list[SemanticTransaction] = []

    def rebase(self, scene: SceneState) -> None:
        self.baseline = scene.clone()
        self.transactions.clear()

    def new_candidate(
        self,
        state: SceneState,
        text: str,
        segment_ids: tuple[str, ...] = (),
        asr_revision: int = 0,
        reason: str = "collecting",
        transaction_id: str | None = None,
    ) -> SemanticTransaction:
        transaction = self.find(transaction_id) if transaction_id else None
        decision = local_decision(state, text)
        if transaction is None or transaction.status != "candidate":
            transaction = SemanticTransaction(
                transaction_id=transaction_id or uuid.uuid4().hex[:16],
                text=text,
            )
            self.transactions.append(transaction)
        transaction.text = text
        transaction.segment_ids = segment_ids
        transaction.asr_revision = asr_revision
        transaction.reason = reason
        transaction.operations = decision.operations
        signature = operation_signature(decision.operations)
        if signature and signature == transaction.operation_signature:
            transaction.stable_revision_count += 1
        else:
            transaction.stable_revision_count = 1 if signature else 0
            transaction.stable_since = time.time() if signature else None
        transaction.operation_signature = signature
        transaction.unresolved_slots = (
            ("incomplete_clause",) if decision.status == "wait" else ()
        )
        transaction.source = decision.source
        return transaction

    def find(self, transaction_id: str | None) -> SemanticTransaction | None:
        if not transaction_id:
            return None
        return next(
            (
                item
                for item in reversed(self.transactions)
                if item.transaction_id == transaction_id
            ),
            None,
        )

    def commit(
        self,
        transaction_id: str,
        operations: tuple[SceneOperation, ...],
        source: str,
        before: SceneState,
        after: SceneState,
    ) -> SemanticTransaction:
        transaction = self.find(transaction_id)
        if transaction is None:
            raise ValueError("unknown semantic candidate")
        transaction.operations = operations
        transaction.source = source
        transaction.status = "committed"
        transaction.committed_at = time.time()
        transaction.scene_version_before = before.version
        transaction.scene_version_after = after.version
        return transaction

    def discard(self, transaction_id: str, status: str = "discarded") -> None:
        transaction = self.find(transaction_id)
        if transaction and transaction.status == "candidate":
            transaction.status = status

    def preview_revoke(self, segment_ids: tuple[str, ...]) -> tuple[SceneState, list[str]]:
        targets = set(segment_ids)
        revoked = [
            item.transaction_id
            for item in self.transactions
            if item.status == "committed" and targets.intersection(item.segment_ids)
        ]
        return self.rebuild(exclude=set(revoked)), revoked

    def revoke(self, transaction_ids: list[str]) -> SceneState:
        targets = set(transaction_ids)
        now = time.time()
        for transaction in self.transactions:
            if transaction.transaction_id in targets and transaction.status == "committed":
                transaction.status = "revoked"
                transaction.revoked_at = now
        return self.rebuild()

    def rebuild(self, exclude: set[str] | None = None) -> SceneState:
        excluded = exclude or set()
        state = self.baseline.clone()
        for transaction in self.transactions:
            if (
                transaction.status == "committed"
                and transaction.transaction_id not in excluded
            ):
                state = state.apply(transaction.operations)
        return state

    def recent(self, limit: int = 50) -> list[dict]:
        return [item.to_dict() for item in self.transactions[-limit:]]

    def compact(self, maximum: int = 200, retain: int = 50) -> int:
        if len(self.transactions) <= maximum:
            return 0
        cutoff = max(0, len(self.transactions) - retain)
        archived = self.transactions[:cutoff]
        for transaction in archived:
            if transaction.status == "committed":
                self.baseline = self.baseline.apply(transaction.operations)
        self.transactions = self.transactions[cutoff:]
        return len(archived)
