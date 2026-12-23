import 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
import { workerEvents } from '../events/constants.js';

// ============================================================
// INICIALIZAÇÃO DO WORKER
// ============================================================

// Informa no console que o Worker responsável pelo treinamento
// e pelas recomendações foi inicializado.
console.log('Model training worker initialized');

// Contexto global que armazenará os dados necessários para
// transformar usuários e produtos em vetores numéricos.
let _globalCtx = {};

// Variável que armazenará a rede neural treinada.
let _model = {};

// ============================================================
// PESOS DAS CARACTERÍSTICAS (FEATURES)
// ============================================================

// Define a importância de cada característica na recomendação.
// Quanto maior o peso, maior será a influência daquela
// característica na representação numérica do produto.
// A soma dos pesos é igual a 1 (100%).
const WEIGHTS = {
    category: 0.4, // Categoria representa 40% da importância.
    color: 0.3,    // Cor representa 30% da importância.
    price: 0.2,    // Preço representa 20% da importância.
    age: 0.1,      // Idade representa 10% da importância.
};

// ============================================================
// NORMALIZAÇÃO DOS DADOS
// ============================================================

// Converte um valor para uma escala entre 0 e 1.
// Isso é importante porque os dados possuem escalas diferentes.
// Por exemplo:
// - Preço: pode variar entre 50 e 5000.
// - Idade: pode variar entre 18 e 80.
// A normalização coloca esses valores em uma escala comparável.
// Fórmula: (valor - mínimo) / (máximo - mínimo)
// O || 1 evita uma divisão por zero caso mínimo e máximo sejam iguais.
const normalize = (value, min, max) => (value - min) / ((max - min) || 1);

// ============================================================
// CONSTRUÇÃO DO CONTEXTO DOS DADOS
// ============================================================
function makeContext(catalog, users) {

    // Extrai todas as idades dos usuários.
    const ages = users.map(u => u.age);

    // Extrai os preços de todos os produtos do catálogo.
    const prices = catalog.map(p => p.price);

    // Identifica a menor e a maior idade dos usuários.
    // Esses valores serão utilizados na normalização.
    const minAge = Math.min(...ages);
    const maxAge = Math.max(...ages);

    // Identifica o menor e o maior preço dos produtos.
    const minPrice = Math.min(...prices);
    const maxPrice = Math.max(...prices);

    // Cria uma lista contendo apenas cores únicas do catálogo.
    // Exemplo: ['Preto', 'Branco', 'Azul'].
    const colors = [...new Set(catalog.map(p => p.color))];

    // Cria uma lista contendo apenas categorias únicas.
    // Exemplo: ['Eletrônicos', 'Roupas', 'Calçados'].
    const categories = [...new Set(catalog.map(p => p.category))];

    // Cria um índice numérico para cada cor.
    // Exemplo:
    // {
    //     Preto: 0,
    //     Branco: 1,
    //     Azul: 2
    // }
    //
    // Esse índice será utilizado na codificação One-Hot.
    const colorIndex = Object.fromEntries(
        colors.map((color, index) => {
            return [color, index];
        })
    );

    // Cria um índice numérico para cada categoria.
    // Exemplo:
    // {
    //     Eletrônicos: 0,
    //     Roupas: 1,
    //     Calçados: 2
    // }
    const categoryIndex = Object.fromEntries(
        categories.map((category, index) => {
            return [category, index];
        })
    );

    // --------------------------------------------------------
    // CÁLCULO DA MÉDIA DE IDADE DOS COMPRADORES POR PRODUTO
    // --------------------------------------------------------
    // Calcula a média entre a menor e a maior idade.
    // Será utilizada como referência caso um produto
    // ainda não tenha sido comprado por nenhum usuário.
    const midAge = (minAge + maxAge) / 2;

    // Objetos responsáveis por armazenar:
    // ageSums: soma das idades dos compradores de cada produto.
    // ageCounts: quantidade de compradores de cada produto.
    const ageSums = {};
    const ageCounts = {};

    // Percorre todos os usuários.
    users.forEach(user => {
        // Percorre os produtos comprados por cada usuário.
        user.purchases.forEach(p => {
            // Soma a idade do usuário ao total daquele produto.
            // Caso seja a primeira ocorrência, começa em zero.
            ageSums[p.name] = (ageSums[p.name] || 0) + user.age;

            // Incrementa a quantidade de compradores do produto.
            ageCounts[p.name] = (ageCounts[p.name] || 0) + 1;
        });
    });

    // Calcula a idade média dos compradores de cada produto.
    const productAverageAges = Object.fromEntries(
        catalog.map(product => {
            // Se o produto tiver compradores, calcula a média.
            // Caso contrário, utiliza a idade média geral como referência.
            const avg = ageCounts[product.name]
                ? ageSums[product.name] / ageCounts[product.name]
                : midAge;

            // Normaliza a idade média para uma escala de 0 a 1.
            return [product.name, normalize(avg, minAge, maxAge)];
        })
    );

    // Retorna todas as informações necessárias para
    // codificar usuários e produtos posteriormente.
    return {
        catalog,
        users,
        colorIndex,
        categoryIndex,
        minAge,
        maxAge,
        minPrice,
        maxPrice,
        productAverageAges,
        numCategories: categories.length,
        numColors: colors.length,

        // Define a quantidade de características de cada vetor:
        // 1 preço + 1 idade + quantidade de categorias + quantidade de cores.
        dimensions: 2 + categories.length + colors.length
    };
}


// ============================================================
// CODIFICAÇÃO ONE-HOT COM PESO
// ============================================================
// Transforma um índice em um vetor One-Hot.
// Exemplo:
// Índice 1 com tamanho 3:
// [0, 1, 0]
// Depois multiplica cada posição pelo peso informado.
// Assim, além de identificar a característica,
// também define sua importância na recomendação.
const oneHotWeighted = (index, length, weight) => tf.oneHot(index, length).cast('float32').mul(weight);


// ============================================================
// CODIFICAÇÃO DOS PRODUTOS
// ============================================================
function encodeProduct(product, ctx) {

    // --------------------------------------------------------
    // PREÇO
    // --------------------------------------------------------
    // Normaliza o preço do produto utilizando o menor e maior
    // preço encontrados no catálogo.
    // Em seguida, multiplica pelo peso do preço (20%).
    // Observação: o nome correto da variável seria price.
    const prince = tf.tensor1d([
        normalize(
            product.price,
            ctx.minPrice,
            ctx.maxPrice
        ) * WEIGHTS.price
    ]);

    // --------------------------------------------------------
    // IDADE MÉDIA DOS COMPRADORES
    // --------------------------------------------------------
    // Recupera a idade média normalizada dos compradores
    // daquele produto.
    // Caso não exista informação, utiliza 0.5 como valor padrão.
    // Multiplica pelo peso da idade (10%).
    const age = tf.tensor1d([
        (ctx.productAverageAges[product.name] ?? 0.5) * WEIGHTS.age
    ]);

    // --------------------------------------------------------
    // CATEGORIA
    // --------------------------------------------------------
    // Transforma a categoria em um vetor One-Hot ponderado.
    // Exemplo:
    // Categoria: Roupas
    // Índice: 1
    // Vetor: [0, 0.4, 0]
    const category = oneHotWeighted(
        ctx.categoryIndex[product.category],
        ctx.numCategories,
        WEIGHTS.category
    );

    // --------------------------------------------------------
    // COR
    // --------------------------------------------------------
    // Transforma a cor em um vetor One-Hot ponderado.
    // Exemplo:
    // Cor: Branco
    // Índice: 1
    // Vetor: [0, 0.3, 0]
    const color = oneHotWeighted(
        ctx.colorIndex[product.color],
        ctx.numColors,
        WEIGHTS.color
    );

    // Junta todos os vetores em um único vetor numérico.
    // Estrutura: [preço, idade, categorias..., cores...]
    // Esse vetor será a representação matemática do produto.
    return tf.concat([prince, age, category, color]);
}


// ============================================================
// CODIFICAÇÃO DOS USUÁRIOS
// ============================================================
function encodeUser(user, ctx) {

    // Verifica se o usuário possui histórico de compras.
    if (user.purchases.length) {

        // Codifica cada produto comprado pelo usuário.
        // Depois:
        // 1. Empilha os vetores em uma matriz.
        // 2. Calcula a média das características.
        // 3. Transforma o resultado em uma matriz de uma linha.
        // Dessa forma, o perfil do usuário representa
        // uma média das características dos produtos comprados.
        return tf.stack(
            user.purchases.map(
                product => encodeProduct(product, ctx)
            )
        ).mean(0).reshape([1, ctx.dimensions]);
    }

    // Caso o usuário não tenha compras anteriores,
    // cria um vetor inicial utilizando apenas sua idade.
    // Essa abordagem permite trabalhar com novos usuários
    // mesmo sem histórico de compras (Cold Start).
    return tf.concat1d([
        tf.zeros([1]),
        // Idade normalizada e ponderada.
        tf.tensor1d([
            normalize(user.age, ctx.minAge, ctx.maxAge) * WEIGHTS.age
        ]),

        // Zera todas as características de categorias.
        tf.zeros([ctx.numCategories]),

        // Zera todas as características de cores.
        tf.zeros([ctx.numColors])
    ]).reshape([1, ctx.dimensions]);
}


// ============================================================
// CRIAÇÃO DOS DADOS DE TREINAMENTO
// ============================================================
function createTrainingData(ctx) {
    // Arrays que armazenarão os dados de entrada e as respostas esperadas.
    const inputs = [];
    const labels = [];

    // Considera somente usuários que possuem histórico de compras.
    ctx.users.filter(u => u.purchases.length)
        .forEach(user => {
            // Transforma o perfil do usuário em um vetor numérico.
            // dataSync() extrai os valores do tensor para um array.
            const userVector = encodeUser(user, ctx).dataSync();

            // Compara o usuário com todos os produtos do catálogo.
            ctx.catalog.forEach(product => {
                // Codifica o produto em um vetor numérico.
                const productVector = encodeProduct(product, ctx).dataSync();

                // Define o resultado esperado (label):
                // 1 = produto já foi comprado pelo usuário.
                // 0 = produto não foi comprado pelo usuário.
                // A rede neural aprenderá a identificar essa relação.
                const label = user.purchases.some(
                    p => p.name === product.name
                ) ? 1 : 0;

                // Combina o vetor do usuário com o vetor do produto.
                // Entrada da rede:
                // [características do usuário + características do produto]
                inputs.push([...userVector, ...productVector]);

                // Armazena a resposta esperada.
                labels.push(label);
            });
        });

    // Converte os arrays JavaScript em tensores do TensorFlow.js.
    return {
        xs: tf.tensor2d(inputs),

        // Cada linha representa a classificação esperada
        // para uma combinação de usuário e produto.
        ys: tf.tensor2d(labels, [labels.length, 1]),

        // A entrada possui duas vezes a quantidade de dimensões,
        // pois combina o vetor do usuário com o vetor do produto.
        inputDimensions: ctx.dimensions * 2
    };
}


// ============================================================
// CONFIGURAÇÃO E TREINAMENTO DA REDE NEURAL
// ============================================================
async function configureNeuralNetAndTrain(trainData) {

    // Cria um modelo sequencial.
    // Nesse modelo, cada camada recebe a saída da camada anterior.
    const model = tf.sequential();

    // --------------------------------------------------------
    // PRIMEIRA CAMADA OCULTA
    // --------------------------------------------------------
    // Recebe os dados de entrada e possui 128 neurônios.
    // A função ReLU ajuda a rede a aprender relações não lineares.
    model.add(
        tf.layers.dense({
            inputShape: [trainData.inputDimensions],
            units: 128,
            activation: 'relu'
        })
    );

    // --------------------------------------------------------
    // SEGUNDA CAMADA OCULTA
    // --------------------------------------------------------
    // Camada intermediária com 64 neurônios.
    model.add(
        tf.layers.dense({
            units: 64,
            activation: 'relu'
        })
    );

    // --------------------------------------------------------
    // TERCEIRA CAMADA OCULTA
    // --------------------------------------------------------
    // Camada intermediária com 32 neurônios.
    model.add(
        tf.layers.dense({
            units: 32,
            activation: 'relu'
        })
    );

    // --------------------------------------------------------
    // CAMADA DE SAÍDA
    // --------------------------------------------------------
    // Possui apenas um neurônio.
    // A função Sigmoid retorna um valor entre 0 e 1.
    // Esse valor representa a probabilidade estimada
    // de o usuário ter interesse naquele produto.
    model.add(
        tf.layers.dense({
            units: 1,
            activation: 'sigmoid'
        })
    );

    // --------------------------------------------------------
    // COMPILAÇÃO DO MODELO
    // --------------------------------------------------------
    model.compile({
        // Adam é o algoritmo responsável por ajustar os pesos
        // da rede neural durante o treinamento.
        optimizer: tf.train.adam(0.01),

        // Binary Crossentropy é utilizada em problemas
        // de classificação binária (resultado 0 ou 1).
        loss: 'binaryCrossentropy',

        // Accuracy mede a proporção de previsões classificadas
        // corretamente durante o treinamento.
        metrics: ['accuracy']
    });

    // --------------------------------------------------------
    // TREINAMENTO
    // --------------------------------------------------------
    await model.fit(trainData.xs, trainData.ys, {

        // Quantidade de vezes que a rede percorrerá
        // todo o conjunto de treinamento.
        epochs: 100,

        // Quantidade de amostras processadas em cada lote.
        batchSize: 32,

        // Embaralha os dados a cada época para evitar
        // que a ordem das amostras influencie o aprendizado.
        shuffle: true,

        // Executado ao final de cada época de treinamento.
        callbacks: {

            onEpochEnd: (epoch, logs) => {

                // Envia informações do treinamento para a aplicação
                // principal através do sistema de mensagens do Worker.
                postMessage({
                    type: workerEvents.trainingLog,

                    // Número da época atual (começa em zero).
                    epoch: epoch,

                    // Valor da função de perda.
                    // Quanto menor, melhor o ajuste em relação
                    // aos dados de treinamento.
                    loss: logs.loss,

                    // Percentual de acertos do modelo.
                    accuracy: logs.acc
                });
            }
        }
    });

    // Retorna o modelo depois que o treinamento termina.
    return model;
}


// ============================================================
// PROCESSO PRINCIPAL DE TREINAMENTO
// ============================================================
async function trainModel({ users }) {

    // Exibe os usuários recebidos para treinamento.
    console.log('Training model with users:', users);

    // Informa à aplicação principal que o processo avançou.
    postMessage({
        type: workerEvents.progressUpdate,
        progress: { progress: 50 }
    });

    // Busca o catálogo de produtos em um arquivo JSON.
    const catalog = await (await fetch('/data/products.json')).json();

    // Constrói o contexto com as informações necessárias
    // para normalização e codificação dos dados.
    const context = makeContext(catalog, users);

    // Gera e armazena o vetor numérico de cada produto.
    context.productVectors = catalog.map(product => {

        return {
            name: product.name,

            // Preserva os dados originais do produto.
            // Eles serão utilizados posteriormente na recomendação.
            meta: { ...product },

            // Armazena a representação numérica do produto.
            vector: encodeProduct(product, context).dataSync()
        };
    });

    // Armazena o contexto globalmente para que possa ser
    // reutilizado posteriormente durante as recomendações.
    _globalCtx = context;

    // Cria os dados de treinamento combinando usuários e produtos.
    const trainingData = createTrainingData(context);

    // Configura a rede neural e inicia seu treinamento.
    // Ao finalizar, guarda o modelo treinado na variável global.
    _model = await configureNeuralNetAndTrain(trainingData);

    // Envia um registro adicional de treinamento.
    postMessage({
        type: workerEvents.trainingLog,
        epoch: 1,
        loss: 1,
        accuracy: 1
    });
}


// ============================================================
// SISTEMA DE RECOMENDAÇÃO
// ============================================================
function recommend(user, ctx) {

    // Impede recomendações caso ainda não exista um modelo treinado.
    if (!_model) return;

    // Utiliza o contexto recebido como parâmetro.
    // Caso não seja informado, utiliza o contexto global.
    const context = ctx || _globalCtx;

    // Converte o perfil do usuário em um vetor numérico.
    const userVector = encodeUser(user, context).dataSync();

    // Combina o vetor do usuário com o vetor de cada produto.
    // Cada combinação será enviada para a rede neural,
    // que calculará a probabilidade estimada de interesse.
    const inputs = context.productVectors.map(({ vector }) => {
        return [...userVector, ...vector];
    });

    // Converte as combinações em um tensor bidimensional.
    const inputTensor = tf.tensor2d(inputs);

    // Executa a previsão utilizando o modelo treinado.
    const predictions = _model.predict(inputTensor);

    // Extrai as probabilidades calculadas pela rede neural.
    const scores = predictions.dataSync();

    // Combina os dados originais dos produtos com suas pontuações.
    const recommendations = context.productVectors.map((item, index) => {
        return {
            ...item.meta, // Preserva os dados originais do produto.

            // Nome do produto.
            name: item.name,

            // Score representa a pontuação calculada pelo modelo.
            // Quanto maior o valor, maior a previsão de interesse.
            score: scores[index]
        };
    });

    // Ordena os produtos da maior para a menor pontuação.
    const sortedRecommendations = recommendations.sort(
        (a, b) => b.score - a.score
    );

    // Envia as recomendações ordenadas para a aplicação principal.
    postMessage({
        type: workerEvents.recommend,
        user,
        recommendations: sortedRecommendations
    });
}

// ============================================================
// GERENCIAMENTO DOS EVENTOS DO WORKER
// ============================================================
// Mapeia cada tipo de evento recebido para sua respectiva função.
// trainModel:
// Inicia o treinamento da rede neural.
// recommend:
// Executa a recomendação de produtos para um usuário.
const handlers = {
    [workerEvents.trainModel]: trainModel,
    [workerEvents.recommend]: d => recommend(d.user, _globalCtx)
};

// ============================================================
// RECEBIMENTO DE MENSAGENS
// ============================================================
// O Worker fica aguardando mensagens enviadas pela aplicação principal.
// Quando uma mensagem chega:
// 1. Extrai a ação solicitada.
// 2. Separa os demais dados recebidos.
// 3. Localiza o manipulador correspondente.
// 4. Executa a função responsável pela ação.
self.onmessage = e => {
    const { action, ...data } = e.data;
    // Verifica se existe um manipulador para a ação recebida.
    if (handlers[action]) {
        handlers[action](data);
    }
};
