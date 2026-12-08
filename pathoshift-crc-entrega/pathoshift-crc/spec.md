# SPEC — PathoShift-CRC: classificação de tecido colorretal com pré-processamento robusto

| Campo | Valor |
|---|---|
| Versão | 1.0 (rascunho para aprovação do grupo) |
| Data | 06/12/2026 |
| Entrega (Moodle) | **07/12/2026, 23h59 (Brasília)**. Um único `.zip` |
| Apresentação | 08/12/2026, em sala, com todos os integrantes |
| Documento irmão | `plan.md` (o *como*: arquitetura, tarefas e cronograma) |

> Esta spec descreve **o quê** e **por quê**. Decisões de implementação ficam no `plan.md`.
> Itens marcados com **[DECIDIR]** precisam de confirmação do grupo. Itens marcados com **[VERIFICAR]** dependem de abrir os arquivos do pacote da disciplina.

---

## 1. Contexto e problema

Imagens histopatológicas H&E variam em cor, iluminação, foco, compressão e origem. Um classificador treinado em imagens "limpas" tende a perder desempenho quando essas condições mudam (mudança de domínio). O trabalho pede um pipeline de classificação de **tiles individuais** de tecido colorretal e uma investigação experimental: **uma escolha de pré-processamento torna a solução mais robusta?**

O trabalho é **experimental e não clínico**. Nenhum resultado é diagnóstico, laudo ou recomendação médica.

## 2. Objetivo

Entregar um pipeline **reproduzível**, executável em CPU, que:

1. classifica tiles 224×224 em 9 classes de tecido (ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM);
2. compara um **baseline simples** com uma **proposta de pré-processamento** sob o mesmo protocolo;
3. mede a **queda de desempenho** sob perturbações determinísticas (`robustness.csv`);
4. analisa erros e limitações de forma honesta.

## 3. Fora de escopo (non-goals)

- Processamento de *Whole Slide Images* e agregação por lâmina.
- Validação por paciente: o dataset não traz ID de paciente por tile.
- Qualquer alegação de segurança, eficácia clínica ou substituição de profissional.
- Maximizar a acurácia a qualquer custo: a nota avalia a comparação e o rigor, não só o número final.
- Dados externos, rótulos adicionais e modelos treinados no conjunto de robustez.

## 4. Pergunta de investigação e hipótese

**Aprovada pelo grupo (06/12).** Pergunta:

> **Q:** Aumentar cor e qualidade de imagem no treino é mais robusto que normalizar a cor (Reinhard em LAB) para preservar o F1-macro sob as perturbações de `robustness.csv`, em comparação com o baseline sem pré-processamento?

- **H1:** a proposta (normalização e/ou aumentação) reduz a queda de F1-macro entre validação e robustez (ΔF1) em relação ao baseline.
- **H0:** não há redução de ΔF1, ou a redução é desprezível (menor que 1 p.p.).
- **Métrica primária:** F1-macro em `robustness.csv` da configuração escolhida.
- **Métricas secundárias:** ΔF1 = F1-macro(validação) − F1-macro(robustez); F1 por classe; F1-macro **por tipo de perturbação** (cor/brilho, JPEG, desfoque, ruído); matriz de confusão; calibração (opcional).
- Um **resultado negativo** bem medido é válido e deve ser reportado como tal.

Perguntas alternativas aceitáveis, caso o grupo prefira: “Qual espaço de cor (RGB, HSV ou LAB) separa melhor as classes?” e “Rejeitar fundo ou filtrar tiles desfocados melhora as predições?”.

## 5. Cenários de uso (user stories)

- **US-1, professor(a)/avaliador(a):** quer, a partir do `README`, instalar as dependências e gerar `predictions_validation.csv` e `predictions_robustness.csv` com um comando, em CPU, em até 10 min por manifesto, e validá-los com `evaluate_pathoshift_crc.mjs`.
- **US-2, grupo:** quer comparar baseline, proposta e ablações **só na validação**, sem tocar a robustez, e então congelar a configuração escolhida.
- **US-3, leitor(a) do relatório:** quer entender hipótese, protocolo, resultados, queda validação→robustez, exemplos visuais de acertos e falhas e limitações em até 6 páginas.
- **US-4, cada integrante:** quer saber explicar a parte que fez na defesa individual.

## 6. Dados (contrato de entrada)

| Arquivo | Conteúdo | Uso permitido |
|---|---|---|
| `train.csv` | 9.000 imagens (1.000 por classe) | **Único** conjunto de treino |
| `validation.csv` | 2.250 imagens (250 por classe) | Escolha de método e hiperparâmetros |
| `robustness.csv` | Perturbações determinísticas (tipo, parâmetros, seed) a aplicar às 2.250 imagens de validação | **Só** avaliação final; nunca seleção |
| `labels.csv` | Rótulos de treino e validação | Supervisão e avaliação local |
| `evaluate_pathoshift_crc.mjs` | Avaliador local (Node, sem dependências) | Validar o contrato e calcular métricas |
| `CITATION.md` | Referência do dataset de origem | Citar no relatório |

- Imagens: TIFF 224×224, RGB, H&E, do NCT-CRC-HE-100K-NONORM (Zenodo). **Não** baixar nem usar outros tiles do arquivo original.
- O dataset tem 11.250 imagens. `robustness.csv` **não** adiciona imagens.
- **Verificado (06/12):** caminhos relativos à raiz do pacote de imagens (ex.: `NCT-CRC-HE-100K-NONORM/ADI/ADI-AAAFLCLY.tif`).
  - `train.csv` / `validation.csv`: `image_id,image_path,label,split`; `labels.csv`: `image_id,label,split`.
  - `robustness.csv`: `image_id,source_image_id,source_image_path,label,perturbation,parameters,seed` (IDs com prefixo `robust_`). Quatro tipos, ~562 cada, parâmetros fixos: `brightness_contrast` (`brightness=0.15;contrast=1.20`), `jpeg` (`quality=35`), `gaussian_blur` (`sigma=1.2`), `gaussian_noise` (`stddev=12`); seed por linha.
  - Avaliador: `node evaluate_pathoshift_crc.mjs --manifest X.csv --predictions Y.csv --output Z.json` (rótulos vêm do manifesto).
  - **Ambiguidade:** semântica de `brightness=0.15` não está definida; a interpretação adotada fica documentada em `perturb.py` e no relatório.

## 7. Requisitos funcionais

### 7.1 Dados e integridade
- **FR-01:** Ler `train.csv`, `validation.csv`, `robustness.csv` e `labels.csv` a partir de um `--data-root` configurável.
- **FR-02:** Verificar que as contagens batem (9.000 / 2.250, balanceamento 1.000 / 250 por classe) e que todos os arquivos existem e abrem.
- **FR-03:** Verificar que não há sobreposição de caminhos entre treino e validação e que todo `image_id` de robustez aponta para uma imagem de validação.
- **FR-04:** O modelo recebe **apenas pixels**. `image_id`, nome de arquivo, caminho e metadados **nunca** entram como feature. *Atenção: o `image_id` tem o rótulo como prefixo (ex.: `TUM_AAAABBBB`) e o caminho provavelmente também.*

### 7.2 Análise inicial (EDA)
- **FR-05:** Reportar a distribuição de classes por partição e as dimensões e modos de cor das imagens.
- **FR-06:** Gerar uma grade de exemplos representativos por classe.
- **FR-07:** Gerar uma inspeção de cor e qualidade: histogramas ou estatísticas por classe em RGB/HSV/LAB, uma medida de foco (variância do Laplaciano) e a fração de fundo branco.

### 7.3 Perturbações de robustez
- **FR-08:** Aplicar a cada imagem de validação a perturbação definida na linha correspondente de `robustness.csv` (cor/brilho, JPEG, desfoque gaussiano ou ruído gaussiano), usando os parâmetros e a seed da linha, de forma **determinística**: duas execuções produzem pixels idênticos.
- **FR-09:** Gerar uma grade visual "original vs. perturbada" por tipo de perturbação, para conferir a implementação.

### 7.4 Baseline
- **FR-10:** Treinar um classificador simples **apenas com `train.csv`**, sem pré-processamento além de leitura e conversão para float.
- **FR-11:** Se houver componentes da etapa 1, reaproveitá-los e **reexecutá-los nos manifestos oficiais atuais**. Da etapa 1 existe `etapa1/main.py` (GUI Tkinter com desfoque gaussiano e Laplaciano); a variância do Laplaciano é reaproveitada como medida de foco na EDA.

### 7.5 Proposta de processamento de imagens
- **FR-12:** Implementar pelo menos uma transformação ou sequência própria e justificada. A proposta padrão tem duas partes:
  - (a) **normalização de cor Reinhard em LAB**, com estatísticas-alvo calculadas **só no treino** e máscara de tecido (rejeição de fundo);
  - (b) **aumentação de cor e qualidade** no treino (jitter HED/brilho/contraste, desfoque, ruído, JPEG), com faixas definidas a priori.
- **FR-13:** As faixas de aumentação e os parâmetros de normalização ficam fixos em arquivo de configuração **antes** de qualquer execução em robustez e são justificados no relatório.

### 7.6 Comparação controlada e ablação
- **FR-14:** Baseline e proposta usam os mesmos manifestos, as mesmas features e classificador (salvo o que a proposta altera), as mesmas seeds e as mesmas métricas.
- **FR-15:** Rodar pelo menos uma ablação simples (ex.: só normalização, só aumentação, ambas).
- **FR-16:** A seleção de hiperparâmetros e da configuração final usa **apenas a validação**. O critério de seleção é declarado antes de rodar.

### 7.7 Predição e contrato de saída
- **FR-17:** Gerar `predictions_validation.csv` (IDs de `validation.csv`) e `predictions_robustness.csv` (IDs de `robustness.csv`) no contrato da §10.
- **FR-18:** `confidence` é a probabilidade da classe prevista, em [0, 1].

### 7.8 Avaliação
- **FR-19:** Validar os dois CSVs com `evaluate_pathoshift_crc.mjs` e guardar a saída.
- **FR-20:** Calcular localmente, para conferir, acurácia, F1-macro, F1 por classe, matriz de confusão, **ΔF1 validação→robustez** e **F1-macro por tipo de perturbação**. Os números globais devem bater com os do avaliador oficial.

### 7.9 Análise de erros
- **FR-21:** Mostrar exemplos visuais de acertos e falhas por classe, incluindo os erros mais confiantes.
- **FR-22:** Mostrar pares "mesma imagem: limpa (acerto) vs. perturbada (erro)", agrupados por tipo de perturbação.
- **FR-23:** Interpretar as confusões principais (ex.: STR↔MUS, DEB↔TUM, ADI↔BACK) em termos de cor e textura.

### 7.10 Relatório e entrega
- **FR-24:** Relatório em PDF de no máximo 6 páginas (sem contar referências e apêndice técnico), com: objetivo e hipótese; dados e partições; pré-processamento; baseline e proposta; protocolo; resultados (incluindo ΔF1); análise de erros; limitações; uma subseção **"Componentes reaproveitados da etapa 1"**; e uma seção **"AI-Assisted Engineering"**.
- **FR-25:** O relatório informa hardware, tempo de treino, tempo de inferência por manifesto e uso de GPU, se houver.
- **FR-26:** O relatório declara ferramentas de IA generativa, modelos pré-treinados (se usados) e como os resultados foram verificados.
- **FR-27:** O `README` traz dependências, comandos, seed e configuração principal. Inclui `requirements.txt`.
- **FR-28:** O `.zip` contém código, README, `requirements.txt`, PDF e os dois CSVs. **Sem** imagens do dataset e sem artefatos acima de 500 MiB.

## 8. Requisitos não funcionais

| ID | Requisito |
|---|---|
| NFR-01 | Executa em 4 núcleos de CPU, 8 GiB de RAM e 3 GiB livres, **sem GPU**. |
| NFR-02 | Inferência de **cada** manifesto em ≤ 10 min no ambiente mínimo. Meta interna: ≤ 3 min. |
| NFR-03 | Determinístico: seed global fixa e registrada. Rodar duas vezes produz CSVs idênticos. |
| NFR-04 | Sem serviços externos de inferência. Modelos pré-treinados, se usados, rodam localmente e são declarados. |
| NFR-05 | Versões de bibliotecas fixadas, e cada execução salva a config usada junto dos resultados. |
| NFR-06 | O pico de memória cabe em 8 GiB: as imagens não ficam todas em RAM ao mesmo tempo, quando possível. |

## 9. Invariantes de integridade experimental (não negociáveis)

- **INV-01:** treino só com `train.csv`.
- **INV-02:** `robustness.csv` **nunca** é usado para treinar, ajustar hiperparâmetros ou escolher configuração. Os resultados de robustez só são gerados **depois** de congelar a escolha (arquivo `outputs/FROZEN_CHOICE.md` com config, critério e data/hora).
- **INV-03:** nenhum atalho por ID, nome de arquivo, caminho ou metadado (FR-04). Existe um teste automatizado que embaralha e renomeia IDs e confere que as predições não mudam.
- **INV-04:** estatísticas de normalização, scaler e qualquer coisa "aprendida" vêm **só do treino**.
- **INV-05:** baseline e proposta seguem o mesmo protocolo (FR-14).
- **INV-06:** sem dados externos ou rótulos adicionais.

## 10. Contrato de saída

Dois arquivos CSV, UTF-8, separador vírgula, **sem coluna de índice**, com cabeçalho exato:

```csv
image_id,predicted_label,confidence
TUM_AAAABBBB,TUM,0.87
```

- `image_id`: exatamente os valores do manifesto (`validation.csv` → `predictions_validation.csv`; `robustness.csv` → `predictions_robustness.csv`), sem faltas nem duplicatas.
- `predicted_label` ∈ {ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM}.
- `confidence` ∈ [0, 1].

## 11. Critérios de aceitação (Definition of Done)

**Pipeline e reprodutibilidade (2,5 pts)**
- [ ] Clone limpo + `pip install -r requirements.txt` + comando único do README geram os dois CSVs.
- [ ] O avaliador oficial aceita os dois CSVs sem erro.
- [ ] Rodar duas vezes gera CSVs idênticos (hash igual).
- [ ] O tempo de inferência por manifesto foi medido e é ≤ 10 min, com 4 threads.

**Processamento de imagens (2,5 pts)**
- [ ] A proposta é implementada pelo grupo, com motivação ligada à EDA (ex.: variação de cor observada).
- [ ] Existe uma comparação justa com o baseline e pelo menos uma ablação.

**Protocolo e métricas (2,0 pts)**
- [ ] Tabela com acurácia, F1-macro e F1 por classe para baseline, proposta e ablações, na validação.
- [ ] Matriz de confusão da configuração escolhida (validação e robustez).
- [ ] O critério de seleção foi declarado antes, e `FROZEN_CHOICE.md` existe com data anterior à execução em robustez.

**Robustez, erros e limitações (2,0 pts)**
- [ ] ΔF1 validação→robustez para baseline e proposta.
- [ ] F1-macro por tipo de perturbação.
- [ ] Figuras com acertos, falhas e pares limpo/perturbado, interpretadas.
- [ ] Limitações: sem split por paciente, mudança de domínio, perturbações sintéticas ≠ variação real, sem validação clínica.

**Relatório e defesa (1,0 pt)**
- [ ] PDF ≤ 6 páginas, com todas as seções de FR-24.
- [ ] Cada integrante consegue explicar código, escolhas de processamento, métricas e resultados.

## 12. Rastreabilidade com a rubrica

| Critério (pontos) | Requisitos |
|---|---|
| Pipeline funcional e reprodutibilidade (2,5) | FR-01–03, FR-17–19, FR-27–28, NFR-01–06 |
| Processamento de imagens e justificativa (2,5) | FR-05–07, FR-12–15 |
| Protocolo e resultados quantitativos (2,0) | FR-14–16, FR-19–20, INV-01–05 |
| Robustez, erros e limitações (2,0) | FR-08–09, FR-20–23 |
| Relatório e defesa individual (1,0) | FR-24–26 |

## 13. Riscos e limitações conhecidas

| Risco | Impacto | Mitigação |
|---|---|---|
| Implementação das perturbações diverge da intenção do manifesto | Resultados de robustez inválidos | Ler as colunas com cuidado, gerar grade visual (FR-09), documentar a interpretação |
| Vazamento pelo prefixo do `image_id` | Nota não integral | FR-04 e teste de INV-03 |
| Tiles do mesmo paciente em treino e validação | Validação otimista | Declarar como limitação. Não há como corrigir |
| Normalização por imagem apaga cor útil (ADI/BACK são quase brancos) | Proposta pode piorar classes de fundo | Máscara de tecido; analisar F1 por classe; resultado negativo é válido |
| Faixas de aumentação "copiadas" de `robustness.csv` | Pode ser visto como ajuste ao teste | Fixar as faixas a priori com justificativa e declarar no relatório |
| Prazo curto (~47 h) | Entrega incompleta | Marco de entrega mínima (baseline + CSVs válidos) antes de qualquer refinamento. Ver `plan.md` |

## 14. Questões em aberto

- **[RESOLVIDO 06/12]** Colunas e formato de `robustness.csv` (nomes dos tipos, parâmetros, seed por linha).
- **[RESOLVIDO 06/12]** Uso do avaliador: `node evaluate_pathoshift_crc.mjs --help`.
- **[RESOLVIDO 06/12]** O que existe da etapa 1 (código, baseline, figuras) e o que será reaproveitado.
- **[RESOLVIDO 06/12]** Pergunta de investigação final (padrão na §4).
- **[RESOLVIDO 06/12]** Trilha E4 (ResNet18) só se M3 sair antes das 06h de 07/12; se usada, declarada no relatório.

## 15. Registro de decisões (06/12/2026)

| ID | Decisão | Justificativa |
|---|---|---|
| D1 | `brightness_contrast`: com x ∈ [0,1], `y = clip((x − 0.5)·contrast + 0.5 + brightness, 0, 1)` | O pacote não define a fórmula. Contraste em torno do cinza médio e brilho aditivo é a leitura mais comum. Documentada como limitação |
| D2 | `jpeg`: Pillow, `quality` da linha, subsampling 4:2:0 padrão | Encoder mais usado; determinístico |
| D3 | `gaussian_blur`: `cv2.GaussianBlur`, ksize automático, `sigma` da linha, borda reflect | Padrão do OpenCV |
| D4 | `gaussian_noise`: `np.random.default_rng(seed).normal(0, stddev)` em escala 0–255, por canal, depois clip e arredondamento para uint8 | Usa a seed da linha → determinístico (FR-08) |
| D5 | Seleção: hiperparâmetros (C) pelo F1-macro da **validação limpa**; **E3 declarada proposta a priori**. As outras configs entram como ablação | Sem viés a favor da aumentação; critério declarado antes de rodar (FR-16) |
| D6 | Reinhard: se a fração de tecido for < 5%, a imagem fica **inalterada** (limiar confirmado na EDA) | Evita amplificar estatísticas de poucos pixels (BACK, ADI) |
| D7 | E4 (ResNet18) é opcional, só se M3 sair antes das 06h de 07/12 | Prioridade P2 |
| D8 | Grupo de uma pessoa: o autor implementa, revisa e defende todas as partes. A divisão do plan §8 não se aplica | — |
| D9 | Relatório em LaTeX local (`report/relatorio.tex`), figuras geradas pelos scripts | Controle das 6 páginas |

### Referências de base
- Kather et al. (2019), *PLoS Med* 16(1):e1002730. doi:10.1371/journal.pmed.1002730 (origem do NCT-CRC-HE-100K).
- Reinhard et al. (2001), "Color Transfer between Images", *IEEE CG&A* 21(5):34–41 (normalização por média e desvio em espaço de cor perceptual).
- Tellez et al. (2019), *Medical Image Analysis* 58:101544. doi:10.1016/j.media.2019.101544. A aumentação de cor (HED/HSV) é essencial para generalizar; normalização + aumentação dá o melhor resultado, mas o ganho da normalização é pequeno; só brilho e contraste é pior que HED/HSV. Base direta para a hipótese H1 e para o desenho 2×2.
