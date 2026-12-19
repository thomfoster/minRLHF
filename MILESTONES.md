# minRLHF — マイルストーンと小作業

計画基準: 2026-12-19 / `ac03ca0521055bc72ed0b06145bc6705f2cedfd8`。
長期方針: [PLAN.md](PLAN.md)。目的と実行選択: [GOAL.md](GOAL.md)。専任ワーカー: [docs/DOT.md](docs/DOT.md)。
状態はこの基準時点の観測。実行時に最新default、PR、runから再確認する。

## 構造と実行する範囲

- `PPOTrainer`がActor、Critic、Environment、Bufferを組み合わせて学習を進める。各moduleとREADME/exampleがこのWorkの調査対象。
- packageの既存学習経路はPyTorchを使い、PPOTrainerは`transformers.get_scheduler`、Bufferは`torch_discounted_cumsum`をimportする。依存宣言は`requirements.txt`にあり、`setup.py`がinstall_requiresとして読む。
- 今回は依存境界の決定準備だけを行う。実装、公開API、依存ファイル、training実行は変更しない。

## Plan ID と Work ID

|Plan ID|計画ノード|Work IDs|
|---|---|---|
|`minrlhf-mingpt-dependency-boundary`|[minGPTデモの依存境界](PLAN.md#plan-id)|`mingpt-dependency-scope`|

各WorkのPlan Refはこの表のPlan IDを一つだけ指す。別の計画正本が適用されないWorkは作らない。

## MS-001: minGPT demo dependency boundary

Outcome: デモの依存意味、実際に必要なpackage、再現可能な確認方法が分かる。
Acceptance: ソース根拠、境界の選択と理由、smoke checkがPLAN/MILESTONESに揃う。
Evidence: 現状のsource observationsはPLAN.mdに記録。Workの受入は未実施。
Status: planned
Work: `mingpt-dependency-scope`（約30分）

現在の依存グラフ: `mingpt-dependency-scope` → 依存契約を満たすデモ実装。後続実装Workは契約が確定するまでreadyにしない。独立した並行Workはない。

## 作業カード

### Work mingpt-dependency-scope
Status: ready
Task: READMEの「dependency free RLHF」が指すminGPTデモの境界を、現行notebook、package import、requirements.txt、setup.pyから確認し、根拠に沿う依存契約とsmoke checkを定める。
Acceptance: PLAN.mdとMILESTONES.mdに確認済み依存、選んだ境界と理由、モデル取得なしで再現できるsmoke checkが記録され、対象ファイルと記述が一致し、公開APIや実装は変更されていない。

## Work details

### Work reference

Work ID: `mingpt-dependency-scope`
Plan Ref: `minrlhf-mingpt-dependency-boundary`

### Inputs and bounded actions

- 対象: `README.md`, `examples/minGPT_example.ipynb`, `minRLHF/*.py`, `requirements.txt`, `setup.py`。minGPT notebookは基準commitで0 bytes、requirements.txtも空。
- 作業: importと実行経路を追い、「Hugging Face統合なしでPyTorch基盤は使う」境界と「第三者runtime依存なし」の違いを評価する。根拠と選択理由をPLANへ記録し、必要packageを明示したno-download smoke checkを示す。

### Verification and dependencies

- 検証: package behaviorを変えず、根拠となるpath/import/依存宣言とsmoke checkが一致することを読み合わせる。今の計画作成では製品suiteやmodel downloadを実行しない。
- 着手条件: 現行defaultと進行中PRを確認する。目的と権限はこの文書で固定し、追加のbusiness IDを推測しない。
- 待ち/失敗/再開: 根拠から一意に境界を選べず所有者判断が必要なら、その選択肢・影響・必要判断を記録して当該Workだけwaitingにする。推測で目的を変えない。
- 条件付き不要: 現時点では対象Workを不要とする証拠なし。

## 完了と再計画

- 1 Workはこの依存境界の判定一つ。実装Workは判定の受入後にだけ具体化する。
- 実行結果・確認時刻・commit・PRは既存TAS run/PRに残し、別の進捗台帳を作らない。
- 次の波へ進む条件はMS-001のAcceptanceを満たし、依存契約に沿う具体的なデモ実装範囲が確定すること。
