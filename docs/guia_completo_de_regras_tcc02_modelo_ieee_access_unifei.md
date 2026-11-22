# Guia Completo de Regras de Formatação e Estilo — TCC02 (Engenharia de Computação - Unifei)

Este documento reúne **todas** as diretrizes extraídas do modelo LaTeX (`access.tex`), combinando as exigências específicas da Unifei com o manual de estilo e submissão do *IEEE Access*.

---

## 1. Estrutura Obrigatória e Regras Específicas da Unifei

* **Seções obrigatórias (nesta ordem exata):**
  1. Introdução
  2. Revisão Bibliográfica
  3. Metodologia
  4. Resultados e Discussão
  5. Agradecimentos
  6. Conclusão
* **Elementos opcionais:** Subseções (se necessário), Apêndices ou Anexos.
  * *Nota:* Embora o texto padrão do IEEE mencione que a seção de Conclusão é opcional, as diretrizes da Unifei no início do documento a tornam **obrigatória**.
* **Ordem dos elementos finais:** Caso existam Apêndices, eles devem ser posicionados **antes** da seção de Agradecimentos (`Acknowledgment`).
* **Metadados no cabeçalho do `.tex`:** Preencher corretamente os campos `\history`, `\doi`, `\dataDaDefesa`, `\title`, `\author` (utilizando `\uppercase{}` nos nomes e `\IEEEmembership{Orientador}` / `\IEEEmembership{Coorientador}`) e `\markboth`.

---

## 2. Título, Autoria, Resumo (*Abstract*) e Palavras-chave

* **Título:**
  * Deve ser escrito com letras maiúsculas e minúsculas (*Title Case* ou *Sentence case*), **nunca** totalmente em CAIXA ALTA.
  * Evitar fórmulas longas com subscritos (fórmulas químicas curtas que identificam elementos, como `"Nd--Fe--B"`, são aceitas).
  * Não utilizar abreviações, exceto quando inevitáveis (ex.: `"IEEE"`).
* **Autoria:**
  * Nomes completos são preferíveis (embora não obrigatórios).
  * Inserir um espaço entre as iniciais dos autores (ex.: `First A. Author`, e não `F.A. Author`).
* **Resumo (*Abstract*):**
  * **Tamanho estrito:** Deve conter **entre 150 e 250 palavras**.
  * **Formato:** Escrito em um **único parágrafo**, autossuficiente (deve funcionar como um microcosmo do artigo completo).
  * **Proibições:** Não pode conter abreviações, notas de rodapé, referências/citações, equações matemáticas exibidas (*display math*) ou tabelas.
  * **Indexação:** Deve incluir 3 ou 4 palavras-chave ou expressões diferentes para facilitar a busca, evitando repetição excessiva (o que pode causar rejeição por mecanismos de busca).
* **Palavras-chave (*Keywords*):**
  * Devem ser listadas em **ordem alfabética**, separadas por vírgulas.

---

## 3. Estilo de Escrita, Gramática e Pontuação (Normas IEEE)

* **Espaçamento e Fontes:**
  * Usar apenas **um espaço** após pontos finais e dois-pontos.
  * Não misturar muitas fontes/tipografias diferentes no mesmo artigo (além da estética, o *MathJax* não suporta fontes exóticas).
* **Abreviações e Siglas:**
  * Definir todas as abreviações e siglas na primeira vez em que aparecerem no corpo do texto, **mesmo que já tenham sido definidas no Resumo (*Abstract*)**.
  * Siglas amplamente conhecidas como `IEEE`, `SI`, `ac` e `dc` não precisam ser definidas.
  * Abreviações que contêm pontos não levam espaços entre as letras (escrever `C.N.R.S.`, e não `C. N. R. S.`).
* **Voz e Pessoa Verbal:**
  * É permitido escrever na 1ª pessoa do singular ou plural (`"I observed that..."` ou `"We observed that..."`) e utilizar a voz ativa em vez da voz passiva.
* **Contrações e Vírgula Serial:**
  * **Evitar contrações:** Escrever `"do not"` em vez de `"don't"`.
  * **Vírgula serial (*Oxford comma*):** É preferencial (`"A, B, and C"` em vez de `"A, B and C"`).
* **Pontuação com Aspas e Parênteses:**
  * No inglês americano, pontos finais e vírgulas ficam **dentro** das aspas (`"like this."`), enquanto outros sinais de pontuação ficam fora (`"outside"!`).
  * Quando um trecho entre parênteses aparece no final de uma frase, o ponto final fica **fora** dos parênteses `(like this).`
  * Quando uma frase completa está entre parênteses, o ponto final fica **dentro** dos parênteses `(A parenthetical sentence is punctuated within the parentheses.)`
* **Hifenização e Prefixos:**
  * Hifenizar modificadores compostos (ex.: `"zero-field-cooled magnetization"`).
  * Prefixos como `non`, `sub`, `micro`, `multi` e `ultra` não são palavras independentes e devem ser unidos diretamente à palavra modificada, geralmente sem hífen.
* **Expressões em Latim e Abreviações Comuns:**
  * *et al.*: Não leva ponto após `et` e deve estar sempre em itálico (`\emph{et al.}`).
  * `i.e.,` (isto é) e `e.g.,` (por exemplo): Levam pontos, são seguidas de vírgula e **não** devem ser escritas em itálico.
* **Erros Gramaticais e Vocabulário Proibido/Corrigido pelo IEEE:**
  * A palavra `"data"` é plural (`"data are"`, nunca `"data is"`).
  * Evitar particípios soltos (*dangling participles*), como `"Using (1), the potential was calculated."` (não deixa claro quem usou). Escrever: `"The potential was calculated by using (1),"` ou `"Using (1), we calculated the potential."`
  * Usar `"micrometer"` em vez de `"micron"`.
  * Usar `"inset"` para se referir a um gráfico dentro de outro gráfico (não `"insert"`).
  * Usar `"remanence"` (substantivo) e `"remanent"` (adjetivo) para magnetização residual (nunca `"remnance"` ou `"remnant"`).
  * Não usar `"issue"` como eufemismo para `"problem"`.
  * Não usar `"essentially"` com o sentido de `"approximately"` ou `"effectively"`.
  * Distinguir corretamente homófonos e termos próximos:
    * *alternatively* (como alternativa) vs. *alternately* (de forma alternada);
    * *whereas* (enquanto que / ao passo que) vs. *while* (eventos simultâneos);
    * *affect* (verbo) vs. *effect* (substantivo);
    * *complement* vs. *compliment*;
    * *discreet* (discreto/reservado) vs. *discrete* (separado/individual);
    * *principal* (principal/chefe) vs. *principle* (princípio/lei);
    * *imply* (implicar/sugerir) vs. *infer* (inferir/deduzir).
  * **Compostos químicos:** Quando não houver proporção definida, separar os símbolos por *en-dash* (`--`). Exemplo: `"NiMn"` indica o composto intermetálico $\text{Ni}_{0.5}\text{Mn}_{0.5}$, enquanto `"Ni--Mn"` indica uma liga de composição genérica $\text{Ni}_x\text{Mn}_{1-x}$.

---

## 4. Números, Unidades e Equações

* **Números, Dimensões e Intervalos:**
  * Sempre colocar zero antes do ponto decimal (`0.25`, nunca `.25`).
  * Indicar dimensões de amostras como `0.1 cm x 0.2 cm` (nunca `0.1 x 0.2 cm²`).
  * Expressar intervalos de valores como `7 to 9` ou `7--9` (nunca `7~9`).
* **Unidades de Medida:**
  * Usar o **Sistema Internacional (SI / MKS)** ou CGS como sistema primário (o **SI é fortemente encorajado**).
  * Unidades inglesas podem ser usadas apenas como secundárias entre parênteses (ex.: `15 Gb/cm² (100 Gb/in²)`) ou quando fizerem parte de nomes comerciais (ex.: `"3½-in disk drive"`).
  * **Nunca** misturar unidades SI e CGS (como corrente em amperes e campo magnético em oersteds) na mesma equação. Se for estritamente necessário misturar unidades, explicitar a unidade de cada grandeza na equação.
  * A abreviação de segundos é `s` (nunca `sec`).
  * A abreviação de centímetro cúbico é `cm³` (nunca `cc`).
  * Não misturar palavras por extenso com símbolos de unidades (escrever `Wb/m²` ou `webers per square meter`, nunca `webers/m²`).
  * Usar ponto central (`\cdot`) para separar unidades compostas (ex.: `A·m²`).
  * O subscrito da permeabilidade do vácuo ($\mu_0$) é o número **zero**, e não a letra `"o"` minúscula.
  * A unidade SI para intensidade de campo magnético $H$ é $\text{A/m}$. Para usar $\text{T}$ (tesla), deve-se referir à densidade de fluxo magnético $B$ ou simbolizar como $\mu_0 H$.
* **Equações:**
  * Numerar consecutivamente entre parênteses alinhados à margem direita: `(1)`, `(2)`, etc.
  * Para tornar as equações compactas, pode-se usar a barra (`/`), a função $\exp$ ou expoentes adequados. Usar parênteses para evitar ambiguidades em denominadores.
  * Pontuar as equações como parte da frase (com vírgula ou ponto final ao término da equação).
  * Definir todos os símbolos usados na equação antes ou imediatamente após sua aparição.
  * Variáveis devem ser escritas em itálico ($T$ para temperatura), enquanto unidades permanecem em fonte normal ($\text{T}$ para tesla).
  * **Citação de equações no texto:** Referenciar apenas pelo número entre parênteses, usando `\eqref{eq}` (ex.: `(1)`). **Nunca** escrever `Eq. (1)` ou `equation (1)`, **exceto** no início de uma frase (`"Equation (1) is..."`).

---

## 5. Regras Específicas de Código LaTeX

* **Referências cruzadas dinâmicas (*soft references*):** Sempre usar comandos como `\eqref{eq}` e `\ref{fig1}` em vez de digitar números fixos como `(1)` ou `Fig. 1`.
* **Ambientes de equações:** **Não** utilizar o ambiente `{eqnarray}` (pois gera espaçamento irregular ao redor dos símbolos de relação). Utilizar `{align}` ou `{IEEEeqnarray}`.
* **Subequações:** Atenção ao ambiente `{subequations}`, pois ele incrementa o contador principal de equações mesmo quando não há números exibidos, podendo causar saltos na numeração (ex.: pular de `(17)` para `(20)`).
* **Uso de `\label`:**
  * Nunca atribuir o mesmo nome de `\label` a elementos distintos (ex.: uma subseção e uma tabela).
  * Nunca colocar o comando `\label` **antes** do `\caption` de uma figura ou tabela (pois ele capturará o contador do elemento anterior).
* **Arrays:** Não usar `\nonumber` dentro do ambiente `{array}`.
* **BibTeX:** Caso utilize BibTeX para gerar a bibliografia, o arquivo `.bib` correspondente deve ser enviado junto com o arquivo `.tex`.

---

## 6. Figuras, Gráficos e Tabelas

* **Citação no texto:**
  * **Figuras:** Sempre usar a abreviação `Fig.` (ex.: `Fig. 1`), **mesmo no início de uma frase**.
  * **Tabelas:** **Nunca** abreviar a palavra `Table`, e numerá-las sempre com **algarismos romanos** (`Table I`, `Table II`, etc.).
* **Posicionamento e Legendas (*Captions*):**
  * Legendas de figuras ficam **abaixo** das figuras (recomenda-se explicar a relevância da figura na legenda).
  * Títulos/legendas de tabelas ficam **acima** das tabelas.
  * Não incluir a legenda dentro da própria imagem, não usar caixas de texto vinculadas e não colocar bordas externas ao redor das figuras.
  * Linhas verticais são opcionais em tabelas.
* **Formatos e Resolução:**
  * **Formatos aceitos:** `.EPS`, `.PDF`, `.PS` (para arte vetorial), `.TIFF`, `.PNG` e `.MPS`.
  * **Arte vetorial:** Todas as fontes devem estar embutidas (*embedded*) ou convertidas em curvas (*outlines*).
  * **Resolução mínima:**
    * Fotos de autores, figuras coloridas ou em tons de cinza: mínimo de **300 dpi**.
    * *Line art* (desenhos compostos apenas por linhas e formas em preto e branco, sem meios-tons) e tabelas salvas como imagem: mínimo de **600 dpi**.
  * **Espaço de cor:** RGB ou CMYK para figuras coloridas; Grayscale para imagens em tons de cinza; Grayscale ou Bitmap para *line art* (neste caso, salvar em `.TIF`/`.TIFF`/`.PNG`).
* **Figuras Compostas (*Multipart Figures*):**
  * Subfiguras devem ser combinadas em um único arquivo antes da submissão final.
  * Cada subfigura deve ser identificada com rótulos centralizados abaixo dela no formato `(a)`, `(b)`, `(c)`, utilizando fonte **Times New Roman, tamanho 8 pt**.
  * Se uma figura composta misturar *line art* e imagem em tons de cinza/colorida, toda a figura deve seguir a regra de resolução mais rigorosa (600 dpi).
* **Dimensões Padrão:**
  * Largura de 1 coluna: `3.5 in` (`88 mm` / `21 picas`).
  * Largura de página inteira (2 colunas): `7.16 in` (`181 mm` / `43 picas`).
  * Altura máxima: `8.5 in` (`216 mm` / `54 picas`), descontando o espaço necessário para a legenda.
  * Evitar figuras menores que a largura de 1 coluna, salvo quando estritamente necessário.
  * Fotos de autores (quando aplicável): exatos `1 in` de largura por `1.25 in` de altura (`25.4 mm x 31.75 mm`).
* **Tipografia e Rótulos de Eixos em Gráficos:**
  * Fontes recomendadas dentro de gráficos: **Times New Roman**, **Helvetica**, **Arial**, **Cambria** e **Symbol**, com tamanho legível entre **8 e 10 pt**.
  * Rotular os eixos com **palavras** (e símbolo opcional), nunca apenas com o símbolo ou apenas com a unidade.
    * *Correto:* `Magnetization (A/m)` ou `Magnetization M (A/m)`
    * *Errado:* `M`, `A/m` ou `Temperature/K`
  * **Multiplicadores:** Escrever `Magnetization (kA/m)` ou `Magnetization (10³ A/m)`. Nunca escrever `Magnetization (A/m) x 1000`.
* **Nomenclatura de Arquivos (Padrão de Submissão IEEE):**
  * **Figuras:** 5 primeiras letras do sobrenome do primeiro autor + número sequencial (ex.: `ander1.tif`, `ander2.ps`).
  * **Tabelas (apenas o corpo, sem legenda):** 5 primeiras letras do sobrenome + `.t` + número sequencial (ex.: `ander.t1.tif`, `ander.t2.ps`).
  * **Fotos de autores:** 5 primeiras letras do sobrenome do autor retratado (ex.: `oppen.ps`). Se dois autores tiverem o mesmo sobrenome, substituir as últimas letras pelas iniciais dos prenomes até diferenciá-los (ex.: `oppmi.tif` e `oppmo.eps`).
* **Validação e Impressão:**
  * O IEEE disponibiliza o *IEEE Graphics Analyzer* (`http://graphicsqc.ieee.org/`) para verificar formato, resolução, espaço de cor, fontes e nomenclatura.
  * Figuras coloridas são publicadas em cores gratuitamente na versão digital (IEEE Xplore), mas são convertidas automaticamente para tons de cinza na versão impressa (a impressão colorida envolve taxa extra).

---

## 7. Agradecimentos, Notas de Rodapé e Referências

* **Agradecimentos (*Acknowledgment*):**
  * Utilizar a grafia americana sem a letra `"e"` após o `"g"`: `Acknowledgment` (sempre no singular, mesmo quando houver vários agradecimentos).
  * Evitar expressões como `"One of us (S.B.A.) would like to thank..."`. Escrever na terceira pessoa nominal: `"F. A. Author thanks..."`.
  * Agradecimentos a órgãos de fomento e apoio financeiro devem ser colocados na nota de rodapé não numerada da primeira página, e não nesta seção.
* **Notas de Rodapé (*Footnotes*):**
  * Devem ser evitadas ao máximo (preferir integrar a informação ao corpo do texto).
  * Quando utilizadas, devem ser numeradas em sobrescrito e posicionadas na parte inferior da coluna onde foram citadas (nunca no fim do artigo como *endnotes*).
  * Notas de rodapé dentro de tabelas devem usar **letras minúsculas sobrescritas** (`a, b, c`).
* **Citações no Texto:**
  * Aparecem na linha do texto, entre colchetes, **antes** da pontuação final (ex.: `...conforme mostrado em [1], [2].`).
  * Múltiplas referências devem ter colchetes individuais separados por vírgula ou *en-dash* (`[1], [2]` ou `[1]--[3]`, nunca `[1, 2]`).
  * Citar apenas pelo número entre colchetes (`[3]`). **Não** escrever `Ref. [3]` ou `reference [3]`, **exceto** no início de uma frase (`"Reference [3] shows..."`).
  * Ao citar uma seção específica de um livro, informar os números das páginas relevantes.
  * Não utilizar notas de fim automáticas do *Word*.
* **Formatação da Lista de Referências:**
  * Cada número deve corresponder a **apenas uma referência** (nunca combinar duas obras sob o mesmo número).
  * Os números ficam alinhados à esquerda, formando uma coluna própria destacada do corpo do texto.
  * **Nomes dos autores:** Abreviar todos os prenomes para iniciais seguidas do sobrenome (ex.: `J. K. Author`). Usar vírgulas antes de sufixos como `Jr.`, `Sr.` e `III`. Listar todos os autores; usar *et al.* apenas quando os nomes completos não estiverem disponíveis (ou em listas extensas conforme previsto no manual).
  * **Títulos de artigos:** Entre aspas, capitalizando apenas a **primeira palavra** do título (além de nomes próprios e símbolos químicos).
  * **Títulos de livros e periódicos:** Em itálico, com iniciais maiúsculas nas palavras principais. Abreviar nomes de periódicos e conferências conforme o padrão IEEE.
  * **Dados obrigatórios:** Incluir páginas (em capítulos de livros), volume, número (*issue*), mês abreviado, ano e DOI (quando disponível). Em patentes, incluir dia e mês de emissão ou aplicação. URLs podem ser incluídas ao final da referência.
  * **Artigos traduzidos:** Fornecer primeiro a citação em inglês, seguida da citação original no idioma estrangeiro.

---

## 8. Biografia dos Autores (Opcional / Padrão Revista)

Geralmente omitida em artigos de conferência, mas caso seja incluída ao final do documento (`\begin{IEEEbiography}`):

* **1º Parágrafo:** Local e data de nascimento (nessa ordem), seguidos da formação acadêmica (tipo de grau, área de formação em **letras minúsculas**, instituição, cidade, estado, país e ano de conclusão).
* **2º Parágrafo:** Deve usar o pronome pessoal (`he` ou `she`) em vez do sobrenome do autor. Lista experiência militar e profissional (cargos com iniciais maiúsculas; o emprego atual deve incluir a localização, enquanto empregos anteriores podem omiti-la), até 3 livros ou artigos publicados (no formato `Título do Livro (Editora, ano)`) e interesses atuais e anteriores de pesquisa.
* **3º Parágrafo:** Inicia com o título e o sobrenome do autor (`Dr. Smith`, `Prof. Jones`, `Mr. Author`, `Ms. Hunter`). Lista filiações a outras sociedades profissionais além do IEEE, prêmios recebidos e atuação em comitês e publicações.

---

## 9. Políticas Editoriais e de Submissão (Contexto IEEE Access)

*(Estas diretrizes fazem parte do template original para submissão à revista IEEE Access; para a entrega do TCC02, seguem-se os trâmites da coordenação da Unifei, mas as regras se aplicam caso o artigo seja submetido a periódicos do IEEE)*:

* **Originalidade e Ética:** O artigo deve ser inédito (não publicado nem em avaliação em outro veículo). Dados ou resultados preliminares não consolidados não devem ser submetidos. A autoria de cortesia (*courtesy authorship*) é fortemente desencorajada, e o autor que submete o trabalho é responsável por obter o consentimento de todos os coautores, orientadores e patrocinadores.
* **Replicabilidade e Rigor Técnico:** O texto deve avançar o estado da arte, citar trabalhos anteriores relevantes e fornecer detalhes metodológicos e dados suficientes para que outros pesquisadores possam replicar os experimentos e cálculos. Resultados extraordinários exigem padrões de prova mais elevados.
* **Submissão Final ao IEEE:** Deve ser feita em formato de duas colunas, enviando os arquivos-fonte editáveis (`.tex`, `.bib`), os arquivos de imagem individuais em alta resolução, o PDF formatado, o formulário eletrônico de direitos autorais (*eCF - IEEE Copyright Form*) e uma folha/PDF com os dados completos de contato de todos os autores, designando um único **Corresponding Author** (responsável por receber as provas finais de revisão).