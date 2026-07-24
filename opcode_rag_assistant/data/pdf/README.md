# PDF input directory

芯片 Datasheet / Programming Guide 属于本地输入，不提交到 Git。

默认配置使用：

- `62740771.LR1110_UM_V2.3.pdf`
- `62785538.LR20xxDatasheet_V2_1.pdf`

已验证的额外 Parser Profile：

- `60852689.DS_SX1261_2 V2-2.pdf`：使用 `--chip-name SX1262` 和
  `--parser-profile sx126x`

将合法获取的手册放到本目录后，通过 `phase1 --pdf ... --chip-name ...`
生成对应芯片的 Raw JSON 与 `commands.json`。PDF 文件名和 Parser Profile
的使用示例见仓库根目录 `README.md`。
