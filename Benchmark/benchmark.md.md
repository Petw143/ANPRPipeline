### Benchmark de tempo de processamento

Foi realizado um benchmark para caracterizar o custo computacional dos diferentes modelos empregados no sistema e do pipeline completo de reconhecimento automático de placas. O objetivo foi medir individualmente o tempo de processamento dos modelos de detecção, classificação do padrão da placa e reconhecimento dos formatos Mercosul e RENAVAM, além de avaliar o impacto da escolha do método de classificação da placa sobre o tempo total de execução do pipeline.

O conjunto de modelos utilizado no benchmark é composto por quatro famílias de modelos: detecção de veículos/placas, reconhecimento de placas no padrão Mercosul, reconhecimento de placas no padrão RENAVAM e classificação do tipo de placa. Para cada uma das quatro famílias, foram avaliadas cinco versões com diferentes tamanhos de modelo, identificadas como Small (S), Nano (N), Medium (M), Large (L) e Extra Large (X), totalizando 20 modelos avaliados individualmente.

Os modelos foram carregados previamente à realização das medições. Dessa forma, o tempo necessário para carregar os pesos dos modelos e inicializar os respectivos objetos não foi incluído nas medidas de inferência. Essa decisão permite que o benchmark represente o custo de processamento de uma entrada por um sistema já inicializado, em vez de medir o custo de inicialização do sistema.

Antes das medições efetivas, foram realizadas três execuções de *warm-up*. Essas execuções não foram contabilizadas nos resultados e tiveram como finalidade reduzir efeitos associados à inicialização das bibliotecas, do ambiente CUDA e das operações executadas na GPU. O warm-up reaproveita as próprias imagens utilizadas no benchmark (ciclando entre elas, caso o número de execuções de aquecimento seja maior que o número de imagens disponíveis), em vez de depender de uma imagem adicional dedicada exclusivamente a esse fim.

Após o aquecimento, foram realizadas 10 medições efetivas para cada modelo. As medições não foram executadas agrupando todas as repetições de um mesmo modelo. Em vez disso, foi utilizado um esquema intercalado entre os modelos. A ordem considera os cinco tamanhos de modelo, S, N, M, L e X, e, dentro de cada tamanho, são executadas as quatro famílias de modelos. Essa sequência é repetida a cada uma das 10 imagens utilizadas como entrada. Dessa maneira, um determinado modelo não é submetido a todas as suas medições consecutivamente antes que os demais modelos sejam executados.

A utilização das medições intercaladas busca reduzir possíveis efeitos sistemáticos associados à execução prolongada do benchmark, como alterações no estado da GPU, temperatura, gerenciamento de memória ou outras variações temporais do ambiente de execução. O objetivo é distribuir esses possíveis efeitos entre os diferentes modelos, tornando a comparação entre eles mais equilibrada.

Para cada execução, o tempo foi medido individualmente para a chamada de inferência do respectivo modelo. Os modelos foram executados com as opções de saída visual e salvamento desabilitadas, de modo que operações de escrita de resultados e geração de arquivos não fossem incorporadas ao tempo medido. O tempo, portanto, corresponde à execução do modelo sobre a entrada fornecida, incluindo o processamento associado à chamada de inferência e às etapas realizadas internamente pelo framework durante essa execução.

Como as execuções são realizadas em GPU, foi empregada sincronização explícita do CUDA antes e depois da região cronometrada. Essa sincronização é necessária porque operações de GPU podem ser executadas de forma assíncrona em relação ao processador. Sem essa sincronização, o cronômetro poderia registrar apenas o tempo necessário para iniciar uma operação na GPU, e não o tempo efetivamente necessário para que ela fosse concluída. Dessa forma, a sincronização utilizada no benchmark permite que o intervalo medido represente efetivamente a duração da execução do processamento na GPU.

### Entradas utilizadas

Para os testes individuais dos modelos, foi utilizado um conjunto de 10 imagens do conjunto de teste (`Dataset/Test/1.jpg` a `Dataset/Test/10.jpg`). Cada uma das 10 medições efetivas de uma configuração (família + tamanho) utiliza uma imagem diferente desse conjunto, em vez de repetir 10 vezes a mesma imagem. A entrada utilizada pelo modelo de detecção corresponde à imagem original correspondente. Para os modelos responsáveis pelo reconhecimento do padrão da placa e pela classificação, foi utilizada a entrada de placa processada a partir da mesma imagem, mantendo a correspondência entre imagem e entrada processada em todas as medições daquela rodada.

A preparação dessas entradas foi realizada previamente ao benchmark dos modelos, uma vez para cada uma das 10 imagens. Assim, o processamento necessário para obter o recorte da placa utilizado como entrada dos modelos individuais não é incorporado artificialmente ao tempo individual de inferência desses modelos. Isso permite medir separadamente o custo de cada modelo, ao mesmo tempo em que garante que cada uma das 10 medições reflita uma imagem de entrada distinta.

### Medição dos modelos individuais

Foram obtidas medidas independentes para cada combinação entre família e tamanho de modelo. Portanto, foram produzidas medições para:

- detecção: S, N, M, L e X;
- reconhecimento Mercosul: S, N, M, L e X;
- reconhecimento RENAVAM: S, N, M, L e X;
- classificação: S, N, M, L e X.

Para cada uma dessas 20 configurações, as 10 medições válidas foram armazenadas individualmente, cada uma associada a uma das 10 imagens de teste utilizadas (identificada no registro bruto pelo nome do arquivo correspondente). Posteriormente, foram calculadas estatísticas descritivas para cada modelo, incluindo média, desvio padrão, valor mínimo e valor máximo.

A média representa o tempo médio de processamento observado nas 10 execuções e constitui a principal medida utilizada para comparar o custo computacional entre os modelos. Como cada uma dessas 10 execuções corresponde a uma imagem diferente, o desvio padrão passa a refletir tanto a variação inerente à execução quanto a variação decorrente do conteúdo da imagem de entrada, enquanto os valores mínimo e máximo indicam a faixa observada entre as 10 imagens utilizadas.

### Classificação por YOLO versus classificação baseada em HSV

Além da comparação entre os diferentes tamanhos dos modelos, foi realizado um experimento específico para avaliar a necessidade de utilizar um modelo YOLO dedicado à classificação do tipo de placa.

O pipeline possui uma etapa responsável por determinar se a placa corresponde ao padrão Mercosul ou ao padrão anterior. Para avaliar o custo dessa etapa, foram comparadas duas alternativas: a classificação utilizando o modelo YOLO de classificação e uma abordagem baseada em análise de cor utilizando HSV.

O método HSV não utiliza um modelo neural adicional. A classificação é realizada por meio da análise da região de interesse e de um critério baseado no espaço de cores HSV. O limiar utilizado no procedimento foi mantido em 0,8, conforme definido no pipeline.

O tempo do classificador HSV também foi medido separadamente, uma vez para cada uma das 10 imagens de teste, e comparado aos tempos dos cinco modelos YOLO de classificação. Para cada tamanho de modelo, foram calculadas a diferença absoluta de tempo entre o classificador YOLO e o método HSV e a redução percentual obtida ao substituir o classificador neural pelo método baseado em HSV.

Essa comparação é importante porque o modelo YOLO pode apresentar capacidade de classificação adequada, mas sua utilização adiciona um custo computacional à execução do pipeline. O método HSV, por outro lado, possui custo de processamento significativamente menor. Portanto, a análise não considera somente a capacidade de classificação, mas também o impacto computacional de cada alternativa.

### Benchmark do pipeline completo

Além da medição isolada dos modelos, foi realizado um segundo benchmark considerando a execução do pipeline completo de reconhecimento de placas.

Nesse experimento, cada tamanho de modelo foi avaliado considerando conjuntamente as diferentes etapas necessárias para processar uma imagem. Foram utilizadas explicitamente as versões correspondentes dos modelos de detecção, Mercosul, RENAVAM e classificação para cada configuração de tamanho.

O tempo do pipeline foi medido de forma *end-to-end*, isto é, considerando a execução efetiva do fluxo completo para a imagem de entrada, em vez de simplesmente somar os tempos obtidos nos benchmarks individuais. Essa distinção é importante porque o tempo total de uma execução real também pode ser influenciado pela interação entre as diferentes etapas, processamento de imagens, transferência e manipulação de dados e demais operações realizadas pelo pipeline.

Foram avaliadas as cinco configurações de tamanho, S, N, M, L e X, cada uma testada nas mesmas 10 imagens utilizadas no benchmark dos modelos individuais — ou seja, cada configuração de tamanho recebeu exatamente 10 medições, uma por imagem, em vez de 10 repetições sobre uma única imagem. Para cada configuração, também foram realizadas três execuções de aquecimento antes das medições efetivas, reaproveitando as próprias imagens do benchmark.

O pipeline completo também foi executado em duas configurações distintas quanto à classificação do padrão da placa:

1. utilizando o classificador YOLO;
2. utilizando o classificador baseado em HSV.

Como as duas variantes precisam ser comparadas em condições equivalentes, as medições de YOLO e HSV **não** foram organizadas em dois blocos sequenciais (todas as medições de uma variante seguidas por todas as medições da outra). Em vez disso, para cada imagem e cada tamanho, as duas variantes foram medidas de forma intercalada, uma logo em seguida da outra, antes de avançar para a próxima combinação de imagem/tamanho — de forma análoga ao intercalamento já utilizado entre as famílias de modelo. Essa escolha foi motivada pela mesma preocupação que justifica o intercalamento entre modelos: qualquer deriva sistemática do ambiente ao longo da execução do benchmark (aquecimento da GPU, gerenciamento de memória, entre outros) precisa ser distribuída igualmente entre as duas variantes, e não recair inteiramente sobre a variante que seria executada por último caso as medições fossem feitas em blocos separados. Dessa forma, foi possível medir não apenas o custo isolado dos dois classificadores, mas também verificar, em condições comparáveis, quanto a substituição do classificador YOLO pelo método HSV efetivamente reduz o tempo total de processamento do sistema.

### Comparação do tempo total

A comparação entre as duas versões do pipeline foi realizada para cada tamanho de modelo, com as duas variantes medidas de forma pareada e intercalada por imagem, conforme descrito na seção anterior. Para cada configuração, foram obtidos:

- tempo médio do pipeline utilizando o classificador YOLO;
- tempo médio do pipeline utilizando HSV;
- diferença absoluta entre os dois tempos;
- redução percentual do tempo obtida com HSV.

Essa análise permite determinar se a economia observada no estágio de classificação individual permanece relevante quando considerada dentro do processamento completo. Isso é particularmente importante porque o classificador representa apenas uma das etapas do sistema. Mesmo que a diferença de tempo entre YOLO e HSV seja muito grande quando essa etapa é analisada isoladamente, o impacto percentual sobre o pipeline completo depende do tempo consumido pelas demais etapas.

Os resultados obtidos demonstraram que a utilização do HSV reduz o tempo total do pipeline em todas as cinco configurações avaliadas. Os tempos médios do pipeline com YOLO foram de aproximadamente 72,55 ms, 87,73 ms, 203,02 ms, 145,64 ms e 453,80 ms para N, S, M, L e X, respectivamente. Com HSV, os tempos correspondentes foram aproximadamente 59,42 ms, 70,15 ms, 177,88 ms, 115,50 ms e 390,10 ms.

Assim, as reduções percentuais observadas no tempo total foram de aproximadamente 18,10% para N, 20,04% para S, 12,38% para M, 20,70% para L e 14,04% para X.

A análise individual da etapa de classificação evidencia uma diferença ainda mais acentuada. O classificador HSV apresentou tempo médio de aproximadamente 0,39 ms, enquanto os modelos YOLO de classificação apresentaram tempos superiores, variando de acordo com o tamanho do modelo. Considerando os valores medidos, a substituição do classificador YOLO pelo HSV resultou em reduções superiores a 95% no tempo dessa etapa para todas as cinco configurações.

Essa diferença demonstra que a abordagem HSV possui um custo computacional muito inferior ao de uma etapa adicional de inferência neural. Entretanto, a análise do pipeline completo mostra uma perspectiva mais relevante para a aplicação: embora a redução percentual do estágio de classificação seja muito elevada, a redução observada no tempo total é menor, pois as demais etapas do sistema continuam sendo executadas. Ainda assim, a substituição proporciona uma redução mensurável e consistente do tempo total de processamento em todas as configurações avaliadas.

### Organização e armazenamento dos resultados

Durante o benchmark, as medições individuais foram armazenadas para permitir posterior análise estatística. Os resultados foram organizados por rodada (imagem), família de modelo e tamanho, possibilitando recuperar os tempos obtidos em cada execução e identificar, no registro bruto, qual imagem originou cada medição.

Após a conclusão das medições, foram gerados arquivos contendo tanto os resultados individuais quanto os resultados sumarizados. O resumo contém, para cada modelo, a média, o desvio padrão, o menor tempo observado e o maior tempo observado. Também foram geradas comparações específicas entre YOLO e HSV, tanto para a etapa individual de classificação quanto para o pipeline completo.

Essa organização permite que os valores apresentados no artigo sejam derivados diretamente das medições realizadas, mantendo separadas as medições brutas e as estatísticas utilizadas para apresentação dos resultados.

### Síntese do procedimento experimental

Em síntese, o procedimento experimental seguiu as seguintes etapas:

1. carregamento dos 20 modelos antes das medições;
2. seleção de 10 imagens do conjunto de teste e preparação prévia, para cada uma delas, da imagem original e do recorte utilizado pelos modelos subsequentes;
3. realização de três execuções de *warm-up*, reaproveitando as próprias imagens do benchmark, sem inclusão dessas execuções nos resultados;
4. execução de 10 medições efetivas para cada modelo, uma por imagem;
5. intercalamento das execuções entre os diferentes tamanhos e famílias de modelos, repetido para cada imagem;
6. sincronização CUDA antes e depois das regiões cronometradas;
7. medição individual dos cinco modelos de cada uma das quatro famílias, para cada imagem;
8. medição independente do classificador HSV, para cada imagem;
9. cálculo de média, desvio padrão, mínimo e máximo das medições;
10. comparação do tempo do classificador YOLO com o classificador HSV;
11. execução do pipeline completo para as cinco configurações de tamanho, nas mesmas 10 imagens;
12. medição do pipeline utilizando classificação YOLO e classificação HSV de forma intercalada por imagem e por tamanho, evitando que uma das variantes seja sistematicamente favorecida ou prejudicada por rodar em um bloco de execução separado;
13. cálculo da diferença absoluta e da redução percentual de tempo proporcionada pelo HSV;
14. armazenamento das medições brutas e dos resultados estatísticos em arquivos para posterior análise.

Dessa maneira, o benchmark permite avaliar o custo computacional tanto de cada componente individual quanto do sistema completo, além de fornecer uma comparação objetiva entre as duas estratégias utilizadas para determinar o padrão da placa, agora baseada em 10 imagens distintas por configuração e em uma comparação pareada e intercalada entre YOLO e HSV no pipeline completo. O procedimento também permite observar o compromisso entre tamanho do modelo e tempo de processamento e quantificar o ganho obtido pela utilização de uma abordagem baseada em HSV em substituição a uma etapa adicional de inferência por rede neural.
