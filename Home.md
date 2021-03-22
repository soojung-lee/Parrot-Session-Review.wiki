# 0. Language Model

- 문장이 문법상, 문맥상 말이 되는지 여부 판단<br></br>최근 문맥상, 상황적 맥락까지 고려하는 모델 등장 like 이루다<br></br>
- 일반적으로 이전 단어를 통해 다음 단어 예측
- 두 가지 카테고리; 1. 통계적 모델, 2. 인공지능 활용 모델<br></br>전자의 한계 때문에 최근 후자로 이동중

# 1. Statistical Model

- count 기반 조건부 확률 이용;<br></br>P(B|A) = P(A+B) / P(A)<br></br><img src = "https://s3.us-west-2.amazonaws.com/secure.notion-static.com/d44dd5a3-cdd9-4311-a38c-6b9a49697a01/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAT73L2G45O3KS52Y5%2F20210322%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20210322T100137Z&X-Amz-Expires=86400&X-Amz-Signature=16e5454eb8a8d42bed9cdaa25c0174b735e00242b2f7ed061b598b88ea0a4404&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22" width="800">
- 한계 = count 기반인 경우 학습 코퍼스 데이터가 방대해야 함. 즉 '희소문제' 발생[=훈련 코퍼스에 등장하지 않은 단어 시퀀스의 경우, 출현 확률이 0이 되어버림]<br></br>스무딩, 백오프, n-gram 등이 해결책으로 제시되었으나 근본적 문제 해결 X...

    https://andre-martins.github.io/docs/eacl2014tutorial.pdf

    https://heiwais25.github.io/nlp/2019/10/06/Language-model-2/

# 2. AI 기반

## Local Representation
- 단어별로 특정값을 통해 표현
### 1. **One-Hot Vector**
    - 단어 별로 원핫인코딩<br></br>ex. [나는], [패럿이], [좋다] → [1,0,0], [0,1,0], [0,0,1]

### 2. **N-gram**
    - unigram: 단어 하나씩 끊어서 출현 확률 계산
    - bigram: 단어 두 개씩 끊어서 출현 확률 계산
    - trigram: 단어 세 개씩 끊어서 출현 확률 계산
    
   ...
    
   - ngram: 단어 n개씩 끊어서 출현 확률 계산

### 3.1. **Bag of Words**
- *COUNT based*
- 출현 빈도만 수치화<br></br>단어 순서, 의미 고려X
- steps)<br></br>
    i) 쉼표, 온점 등 punctuation marks 제거<br></br>
    ii) 대문자 → 소문자<br></br>
    iii) 토큰화; 공백 기준으로 단어 분리<br></br>
    iv) 중복 단어 제거 + 각 단어에 자리값(=인덱스) 부여<br></br>
    v) 인덱스 별로 각 단어 출현 횟수 할당<br></br>

### 3.2. **Document-Term Matrix[DTM]**
   - BoW로 표현한 문장, 문서들을 전부 토큰화, 행렬로 표현<br></br><img src = "https://s3.us-west-2.amazonaws.com/secure.notion-static.com/399f89e1-74b1-456a-b635-f9db5cf184fa/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAT73L2G45O3KS52Y5%2F20210322%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20210322T100542Z&X-Amz-Expires=86400&X-Amz-Signature=8b677881b0a8db2b624c30f4f886769eb7f428257af67c27602e45d1275ee7d4&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22" width="800">
  - BUT<br></br>
       i) 데이터↑ ~ 희소도↑[공간적 낭비 심해짐=computing cost 높아짐]<br></br>
       ii) 단어의 중요도/의미 무시<br></br>ex. 많이 등장한 the가 중요한 단어일까?[The Shakespeare Example]

### 3.3. **Term Frequency - Inverse Document Frequency[TF-IDF]**
   - 단순 count 방법(DTM)의 한계 때문에 등장
   - 단어들의 중요도를 가중치로 표현<br></br>
     가중치 = TF(d, t) * IDF(d, t)<br></br>
     TF(d, t) = 특정 문서 d에서 특정 단어 t의 등장횟수<br></br>
     IDF(d, t) = log(n/(1+DF(t))<br></br>
     DF(t) = 단어 t가 포함된 문서 개수<br></br>
     n = 문서 개수<br></br>
   - 문서의 유사도, 중요도, 문서 내 특정 단어의 중요도 구하기에 사용
   - BUT 여전히 단어의 의미는 고려하지 못함...

## Continuous Representation
- 주변 참고하여 단어 표현

### 1. **Word2Vec**
    - *PREDICTION based*

### 2.1 **LSA**
- *Full Document*
- Topic Modeling 목적. Topic Modeling의 아이디어 제공한 알고리즘<br></br>⇒ 단어의 의미 고려O. TF-IDF의 한계 극복
- Singular Value Decomposition[SVD]를 통해 DTM의 잠재된 의미 이끌어냄, 근접 단어들을 topic으로 묶음<br></br>
  SVD; m*n = m*m * m*n * n*n<br></br>
  <img src = "https://s3.us-west-2.amazonaws.com/secure.notion-static.com/ab02d4d2-6c65-496b-b667-6499223baf11/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAT73L2G45O3KS52Y5%2F20210322%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20210322T100654Z&X-Amz-Expires=86400&X-Amz-Signature=68cae593581cb1fba1c84f3de80dc6d4baca3d8113a6e2b0b615281deb6ed100&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22" width = "400"><br></br>
  ⇒ A를 낮은 차원에서 가장 유사하게 설명(참고로 SVD는 차원 축소할 때 많이 사용됨)

    (+)Truncated SVD; m*n = m*t * t*t * t*n<br></br>
    <img src = "https://s3.us-west-2.amazonaws.com/secure.notion-static.com/d62545ae-4c95-45cd-b6fe-a4bb5aa2202e/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAT73L2G45O3KS52Y5%2F20210322%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20210322T100740Z&X-Amz-Expires=86400&X-Amz-Signature=b4558666f92e4831acfa6506297cbaff4cda615ec5296b67572eb618b233255d&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22" width = "400"><br></br>
     ⇒ 데이터↓ ~ 불필요한 정보↓, 계산비용↓<br></br>& 기존 데이터에서 알 수 없던 잠재적 의미 도출

### 2.2 **Latent Dirichlet Allocation[LDA]**

- 잠재적 디레클레 할당
- 전제)<br></br>
    i) 문서 = 여러 topic의 혼합<br></br>
    ii) 각 topic은 확률 분포에 기반하여 단어 생성<br></br>
    iii) 문서 작성 과정은 다음을 따름;<br></br>
        문서에 사용할 단어 개수 n 선정<br></br>
        → 문서의 topic의 혼합을 확률 분포에 기반하여 결정<br></br>
        → topic 단어 선정 + 선정한 topic에서 단어 출현 확률 분포에 따라 문서 topic 선정<br></br>
        → 위의 과정들 반복<br></br>
- 문서 작성 과정 역추적;<br></br>
    i) 사용자는 알고리즘에게 토픽 개수 k개 알려줌<br></br>
    ii) 모든 단어를 k개 토픽 중 하나에 할당(단어-토픽 1:1 매칭)<br></br>
    iii) 특정 문서의 단어 w가 잘못된 토픽에 할당되어 있고 다른 단어들은 잘 할당되어 있다고 가정하면, 토픽에 w 재할당<br></br>

    기준)<br></br>
        p(topic t | document d) = 특정 문서의 topic 분포 확인<br></br>
        & p(word w | topic t) = w가 어떤 topic에 할당되었는지 확인<br></br>
    
⇒ 어느 정도 학습된 데이터 필요

### 3. **Glove**

- *Windows*

# 3. NLP 모델 평가

### 1. 유사도[Cosine Similarity, Euclidean Distance, Jaccard Similarity]
    - NLP, 추천 시스템 등에서 벡터 간 유사도를 구하기 위해 많이 사용하는 척도<br></br>
      vector element = 각 단어의 출현 횟수
    - i) Cosine Similarity: 두 벡터의 스칼라값이 유사하냐 평가<br></br>
      <img src = "https://s3.us-west-2.amazonaws.com/secure.notion-static.com/b57f5d53-9824-462f-8261-70488f083779/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAT73L2G45O3KS52Y5%2F20210322%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20210322T100813Z&X-Amz-Expires=86400&X-Amz-Signature=52f73b637846c90c2d75d4b983282a77678a5bb475516f95089f3c98b84d5dbb&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22" width = "400"><br></br>
        - -1 ~ +1 범위. -1:완전 반대(180도 차이), 0:상관X(90도 차이), +1:완전 일치(겹침)<br></br>
        <img src = "https://s3.us-west-2.amazonaws.com/secure.notion-static.com/a32bb1e6-b612-4b7a-9775-c302e1fee810/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAT73L2G45O3KS52Y5%2F20210322%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20210322T101009Z&X-Amz-Expires=86400&X-Amz-Signature=49dd90858b01151cf19502a047ac064a0536f7d20c25e72ffdcdecbdc3e83cc9&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22" width = "600">
    - ii) Euclidean Distance: 특정 좌표 기준으로 주변 점들과의 거리 정도에 따라 유사도 판단<br></br>
        - 거리 멈 = 유사도 낮음, 거리 가까움 = 유사도 높음
        - (참고) 벡터 간 스케일 차이가 크면 코사인 유사도, 스케일 차이가 별로 없으면 유클리디안 유사도 사용

        ex) 문서 A: 게임, 액션 단어 각각 1개씩으로만 구성 → (1, 1)<br></br>
        문서 B: 게임, 액션 단어 각각 1,000개씩으로만 구성 → (1000, 1000)<br></br>
        단어 구성 비율만 봤을 때 두 문서는 유사하다고 볼 수 있음(게임 50%, 액션 50%)<br></br>
        (1, 1), (1000, 1000) 사이 유클리디안 유사도는 매우 낮지만, 코사인 유사도는 매우 높게 나타남<br></br>
    - iii) Jaccard Similarity: 각 문서의 word set이 겹치는 정도에 따라 유사도 판단<br></br>
      <img src = "https://s3.us-west-2.amazonaws.com/secure.notion-static.com/5fb110e5-f926-4c94-8ea7-18234db3c201/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAT73L2G45O3KS52Y5%2F20210322%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20210322T101053Z&X-Amz-Expires=86400&X-Amz-Signature=de753e76885b5af6cff2206613e15476525febba079870b4763c36f35a18d2a4&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22" width = "300"><br></br>
         - 겹치는 정도 큼 = 유사도 높음, 겹치는 정도 작음 = 유사도 낮음<br></br>
         <img src = "https://s3.us-west-2.amazonaws.com/secure.notion-static.com/26f4c925-9d9e-480d-a9d9-0f4299eeb7c3/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAT73L2G45O3KS52Y5%2F20210322%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20210322T101137Z&X-Amz-Expires=86400&X-Amz-Signature=6aa5f0dc945ada3ec64f9a3fd87cbdb7244f3ec74e25da0b0db1d1cf88f95f89&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22" width = "400">

    https://joonable.tistory.com/16

    https://specialscene.tistory.com/48

### 2. **Perplexity[PPL]**

    - 외부 데이터로 모델 평가하는 게 아니라, 모델 내부적으로 평가 진행가하는 게 아니라, 모델 내부적으로 평가 진행
    - 단어의 수로 정규화(normalization) 된 테스트 데이터에 대한 확률의 역수<br></br>
       <img src = "https://s3.us-west-2.amazonaws.com/secure.notion-static.com/fe2a8470-29fb-4aed-b61c-c01b0e7b5b79/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAT73L2G45O3KS52Y5%2F20210322%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20210322T101212Z&X-Amz-Expires=86400&X-Amz-Signature=f6172a3f6fd6f6914cd1169c47941b437a8880b95e18f99dc3ac7ef1154f7e6a&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22" width = "800"><br></br>
        PPL을 최소화한다 = N을 최대화한다 = 문장 확률을 최대화한다
    - PPL 작을수록 모델 성능 좋다는 의미
    - 분기계수 기능: PPL = 언어 모델이 특정 단어 예측할 때 평균적으로 갖는 후보군의 개수<br></br>
      ex) PPL = 10 → 테스트 데이터에 대해서 다음 단어를 예측할 때마다 평균적으로 10개의 단어 중에서 선택

    https://wikidocs.net/21697

3. **BiLingual Evaluation Understudy Score[BLEU Score]**

    - 기계번역 결과 및 사람이 번역한 결과 사이 유사도 비교
    - 측정 기준 = n-gram
    - process)<br></br>
      i) 단어 개수로 precision 측정(Ca: 기계 번역, Ref: 사람 번역)<br></br>
      <img src = "https://s3.us-west-2.amazonaws.com/secure.notion-static.com/71b110fb-7f1c-42e8-9639-254aecba91b4/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAT73L2G45O3KS52Y5%2F20210322%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20210322T101250Z&X-Amz-Expires=86400&X-Amz-Signature=e1507b25837a8dd890f8b092e43019aec52fce5906c89ab2972c792766476a14&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22" width = "800">

      *(참고) Confusion Matrix<br></br>
      <img src = "https://s3.us-west-2.amazonaws.com/secure.notion-static.com/1ec5f11d-2aca-4f21-ba33-f645d4ea4645/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAT73L2G45O3KS52Y5%2F20210322%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20210322T101321Z&X-Amz-Expires=86400&X-Amz-Signature=8bddbac3695921094e4ad184c0bf0342ca835e138a362da57541590db26514ed&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22" width = "400"></img>

       <img src = "https://s3.us-west-2.amazonaws.com/secure.notion-static.com/6ddf0aea-e7b0-43f8-babe-ae9aa27de1cd/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAT73L2G45O3KS52Y5%2F20210322%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20210322T101351Z&X-Amz-Expires=86400&X-Amz-Signature=0d9cc203c58f16366cc8f91236a45b8b88a4977006a73a762798f60b7dfe564f&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22" width = "300"><br></br>
        ⇒ 정밀도 = 정답률

        <img src = "https://s3.us-west-2.amazonaws.com/secure.notion-static.com/1ea47d86-44ea-49cc-89ea-d6eaaa1a5db3/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAT73L2G45O3KS52Y5%2F20210322%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20210322T101435Z&X-Amz-Expires=86400&X-Amz-Signature=d990b67a3958c97ba7318e6de160bdb5941d7e794a386cff729405403cc4d43a&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22" width = "300"><br></br>
        ⇒ 재현률 = 민감도 = hit rate

        ii. 중복단어 보정<br></br>
        <img src = "https://s3.us-west-2.amazonaws.com/secure.notion-static.com/ca4e7ff6-e5c9-4c41-8610-424dd09242d2/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAT73L2G45O3KS52Y5%2F20210322%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20210322T101515Z&X-Amz-Expires=86400&X-Amz-Signature=0de5b94c61c764ce4d943e401c21eb234c9a9239194a19e4e735749176e3e13b&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22" width = "800">

        iii. 순서를 고려한 n-gram으로 확장<br></br>
        <img src = "https://s3.us-west-2.amazonaws.com/secure.notion-static.com/9baaf5b1-3140-413e-ba71-8643299ebf2d/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAT73L2G45O3KS52Y5%2F20210322%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20210322T101600Z&X-Amz-Expires=86400&X-Amz-Signature=f49433fb1370fb120e67c4de0992f961cde1b70aa28d8d405485694af44f2f82&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22" width = "800">

    https://sumniya.tistory.com/26

4. **Recall-Oriented Understudy for Gisting Evaluation[ROUGE Score]**
   - 모델이 생성한 요약본/번역본을 사람이 만든 참조본과 대조하여 성능 점수 계산
   - recall + precision 함께 고려<br></br>
     recall = 참조 요약본과 겹치는 시스템 요약본 단어 수 / 참조 요약본 단어 수 [=참조 요약본 단어 중 몇 개가 시스템 요약본 단어와 겹치는지]<br></br>
     => 애초에 시스템 요약본 문장 자체가 길다면 recall은 1에 가까워짐(참조 요약본 단어가 포함될 확률이 커지니까). 그래서 precision도 고려

     precision = 참조 요약본과 겹치는 시스템 요약본 단어 수 / 시스템 요약본 단어 수 [=시스템 요약본 단어 중 몇 개가 시스템 요약본 단어와 겹치는지]<br></br>
     => 모델이 이미 간결한 요약을 하고 있다면 굳이 precision 생각 안하고 recall만 고려해도 됨.

   - i) **ROUGE-N**
        - 단어 대신 참조 텍스트와 시스템 텍스트 사이에 겹치는 n-gram 측정<br></br>
        ex) ROUGE-1: 겹치는 유니그램 개수, ROUGE-2: 겹치는 바이그램 개수, ...
        - process)<br></br>
        i) n값 설정<br></br>
        ii) recall, precision, F1 score 계산 여부 결정

        *(참고) F1-score: <img src = "https://miro.medium.com/max/840/1*zYuwaCDNpYf51H5S4DpDRA.png" width = "400"></img>

   - ii) ROUGE-L
     

![https://s3-us-west-2.amazonaws.com/secure.notion-static.com/08209029-cd98-4585-b59c-4fc9b019edfd/Untitled.png](https://s3-us-west-2.amazonaws.com/secure.notion-static.com/08209029-cd98-4585-b59c-4fc9b019edfd/Untitled.png)

rouge; recall도 어느 저오 봐줌. 문장 요약에 많이 사용. 

skip gram; skip 포함.

[Google Colaboratory](https://colab.research.google.com/drive/1BZFTMEQf2_EeOHBFM-i_Ba0hvL_tMbCc)

![https://s3-us-west-2.amazonaws.com/secure.notion-static.com/c63b18bb-e485-4b10-81bc-83919d970240/Untitled.png](https://s3-us-west-2.amazonaws.com/secure.notion-static.com/c63b18bb-e485-4b10-81bc-83919d970240/Untitled.png)