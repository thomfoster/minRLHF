# minRLHF 長期方針

計画確認日: 2026-12-19。基準: `ac03ca0521055bc72ed0b06145bc6705f2cedfd8`。
文書の役割: このファイルがPlan IDと長期成果の正本。`MILESTONES.md`が実行Workと受入条件、`GOAL.md`が次のready Work、`docs/DOT.md`がそのWorkの実行境界を持つ。

## 目的と変更してはいけない条件

- 目的: `README.md` が示す、PPOによるhuman feedback fine-tuningを教育目的で扱う最小ライブラリ。
- 今回の計画成果: READMEにあるminGPTデモの「dependency free」の意味と依存境界を決め、後続実装の受入条件を作る。
- 保護条件: minRLHF全体の目的を変更しない。READMEにあるJAX版は独立した将来項目として保ち、今回のWorkで選び直さない。計画更新で実装、学習、モデル取得を始めない。
- 事業参照: このTask Packetに許可済みbusiness ID、goal ID、activity ID、assessment receiptはない。READMEのリポジトリ目的を使い、事業参照を推測・複製しない。
- 責務境界: 対象はこのリポジトリの例、Python package、依存宣言。TASの実行・停止・host・budget gateは既存制御面が所有する。

## Plan ID

|Plan ID|Business ID|Goal ID@Revision|Business Activity ID|許可済みTask/Receipt Ref|対象範囲|計画ノード|
|---|---|---|---|---|---|---|
|`minrlhf-mingpt-dependency-boundary`|none (Task Packetに参照なし)|none|none|none|`examples/minGPT_example.ipynb`, `minRLHF/`, `requirements.txt`, `setup.py`|[minGPTデモの依存境界を確定する](MILESTONES.md#ms-001-mingpt-demo-dependency-boundary)|

このPlan IDとWork ID `mingpt-dependency-scope` が計画キーである。READMEの目的または依存前提、当該Workの受入証拠が変わらない限り、HEAD・日付・文言だけを理由にIDを変えない。

## 現在地と根拠

|経路/責務|実装・文書|観測|根拠|
|---|---|---|---|
|目的と将来項目|`README.md`|教育用PPOライブラリ。将来項目にJAX版とminGPTデモを記載|基準commitのREADME|
|minGPTデモ|`examples/minGPT_example.ipynb`|ファイルは空|基準commitで0 bytes|
|依存宣言|`requirements.txt`, `setup.py`|requirementsは空。setup.pyは同ファイルをinstall_requiresへ読む|基準commitの各ファイル|
|学習経路|`minRLHF/actor.py`, `buffer.py`, `environment.py`, `utils.py`, `ppo_trainer.py`|PyTorchを使用。PPOTrainerはtransformers、Bufferはtorch_discounted_cumsumもimport|基準commitのimport行|

同じminGPT依存境界の作業は未着地のPR #6にもある。Work IDを `mingpt-dependency-scope` として再利用し、既存PRの変更を編集・取り込みせず、Plan IDとPlan Refをここで接続する。実行時はdefault、open PR、runの新しい状態を確認する。

## 到達状態から逆算した段階

|段階|利用者が得る成果|必要な証拠|未達原因・依存|次へ進む条件|
|---|---|---|---|---|
|現在の波|minGPTデモが何を「dependency free」と呼ぶか、残る依存と確認方法が明確|実際のexample、import、requirements、setup.pyに基づく短い依存契約とsmoke check|READMEの表現と既存PyTorch/transformers依存の境界が未確定|`mingpt-dependency-scope`のAcceptanceを満たす|
|後続|依存契約に沿うminGPTデモ|実行可能なデモとローカルsmoke check|現在の波の結果が必要|依存契約の検証後に具体化|

現在の実行波は [MILESTONES.md](MILESTONES.md) の約30分Work。別のJAX実装計画はこの計画に混ぜない。
