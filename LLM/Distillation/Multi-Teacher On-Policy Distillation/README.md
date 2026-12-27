# MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training

## 논문

https://arxiv.org/abs/2606.30406

## 요약

### 기존의 한계

- LLM은 여러 능력을 가지고 있는데, 여러 능력을 하나의 모델에 통합하는 것은 어려운 문제이다.
  - Off-Policy Finetune이나 Mix-RL과 같은 기존 방법들은 비효율적이거나 성능 저하를 초래한다. (여기서 Off-Policy Finetune은 여러 teacher가 뱉은 output을 data삼아 SFT하는 것을 의미. Mix-RL도 비슷한 방식임)
- 강화학습을 통해 각각의 Teacher를 습득하고, 학습할 모델(학생)이 스스로 생성한 rollout을 교사 모델의 지식으로 증류시킨다.

### 들어가기 앞서

- **GRPO에 대한 기초지식이 있어야합니다.**

  - GRPO는 Reward Based RL로 보시면 되겠으며, 여기서 Reward는 수학이라면 최종 답이 맞느냐, 코딩이라면 돌아가고 정상적인 결과가 나오는 코드를 짰느냐로, 점수나 2진값으로 loss를 계산하여 학습한다.
  - 여기서 알아야 할 점은, 수학적 추론, 코딩, 지시수행 등 다양한 reward방식이 따지고보면 multi-task라는 점입니다. multi-task는 Positive Transfer가 발생할 수도 있지만, 반대로 Gradient Conflict도 발생할 수 있고, Encoder기반 모델은 Multi-Task head를 여러개 쓰지만, Decoder 기반 모델은 1개의 lm head를 사용하므로, 더 그런 경향이 나타날 수 있습니다.

  - 저자들은 Mix-RL, Cascade 학습방식(커리큘럼 러닝), Model Merge등 다양한 방법들을 각각의 이유에서 부정한다.

  - MOPD는 가중치 공간(Merge를 깜)이나 고정된 데이터셋 공간(Mix, Cascade 방법론들을 깜)이 아닌, 정책 공간에서 직접적으로 여러 Teacher 모델의 능력을 통합한다고 한다.
    - 내 생각에는 Gradient Conflict를 근본적으로 제거할 수 있을 것 같지는 않다. LM-head가 1개기 때문에

- **Distillation for LLMs에 대한 기초 지식이 있어야 합니다.**
  - Off policy는 좀 구식 방법으로 Teacher의 Output Distribution을 다양한 분포비교 알고리즘들(KLD, JSD 등)로 loss를 구성하여, 한마디로 고정된 Teacher의 답변을 Student가 최대한 유사하게 따라하도록 학습한다.
  - On policy는 비교적 신식 방법으로, Student가 샘플링한걸 Teacher가 평가하는 방법론으로 MOPD는 이런 방법론을 따른다고 한다. (자세한 설명은 뒤에서 보는거로.)

### 3. Method

#### 3.1 Pipeline

![1](./img/1.png)

##### Stage 1. General SFT

여기서 Domain Specialised를 노리진 않는다는 것이 중점이다. 여기선 모든 기본 능력을 포함한 말그대로 전체 SFT를 포함한다.

##### Stage 2. Domain-specialised RL Training

여기서, 수학은 수학, 소프트웨어 엔지니어링은 엔지니어링만 집중해서 각각 Reward로 학습시킨다.

변수는
\(d\): 도메인 인덱스
\(\phi_d\): 도메인 Teacher
\(\pi_{\phi_d}\): 도메인 Teacher의 출력 분포를 의미한다. (GRPO에서 old policy를 파이 서브 베타 서브 올드다.)

##### Stage 3. MOPD

Student: Stage 1 모델

Teacher: Stage 2 모델 (Freeze)

-> 데이터셋 정의가 좀 아쉬운데, Stage 3에서는 다중 도메인 데이터셋으로 학습한다고만 되어있어서, Stage 2데이터를 재활용하는지 알기는 어렵다. Appendix A.를 보면 얼추 1/N씩 가져다가 사용한것 같은데, 정황상 같은거 썼을 것도 같고...

###### (1) Prompt Sampling

MOPD를 하려면 Teacher를 선택할 수 있도록 섞인 Mix-RL형태 데이터셋에 model이 뭔지 라벨이 붙어있어야한다.

그거로 적당히 배치를 구성함.

###### (2) Student Rollout

GRPO처럼 Student한테 Rollout을 시킨다. GRPO랑 그냥 똑같음.

###### (3) Teacher Routing and Prefill

샘플링된 데이터에 각 모델 타겟이 있으니까, Student가 생성한 응답을 Teacher에게 전달한다.
Teacher가 Prefill 방식으로, 새로운 아웃풋 분포를 생성시킨다.

##### 여기서 이해해야하는 Prefill

Prefill: 모델 A의 아웃풋을 모델 B는 어떤 토큰 분포로 생각할까? -> 모델 A의 아웃풋 Text를 그라디언트를 끊은채로 그대로 모델 B에 넣어서 출력 토큰 분포를 확인하는 작업.

이해를 돕기 위해, Speculative Decoding이 Prefill의 어떤 원리를 이용해서 대형 모델의 출력 속도를 향상시키는 기법중에 하나다.

###### (4) Student Optimization

reverse KL로 Prefill된 출력과의 분포 차를 줄이는 형태로 학습한다.

~~위와 같은, 학습 방법으로 5가지 장점을 주장한다.~~

1. ~~No Exposure Bias (노출 편향 제거)~~
2. ~~Dense Per-token Supervision (밀집된 토큰 단위 지도 신호)~~
3. ~~Stable Integration in Policy Space (정책 공간에서의 안정적인 통합)~~
4. ~~Modular and Parallel Teachers (모듈화 및 병렬화 가능한 Teacher)~~
5. ~~Same-origin Teacher Stability (동일한 초기 모델 기반 Teacher의 안정성)~~

어려운 이야기 다 때려치우고, 위에 5개를 설명하더라도, Distillation과 GRPO에 관심이 있던 독자들이라면 응당 당연한 소리 하고있다고 생각할 것 같다.

정리해보면 고전 Distillation의 단점은 Teacher의 Output에 전적으로 편향될 수 밖에 없다.
Student의 Rollout도 없이, 단순 한번의 출력을 Teacher에 무조건 맞게 가도록 유도하기 때문이다. (이걸 상쇄하려고 JSD같은게 나오긴 했지만)
또한, 엄밀히 Teacher와 Student의 분포차가 너무나도 크다(모델 사이즈도 다르고). 여기선 둘 다 시작을 동일한 SFT에서 시작하므로, 그런 분포 차가 상대적으로 적을 것이라고 주장한다.

GRPO의 구조적 단점은 ref_model이 결국 학습 전 본인 스스로이고(ref_model이 모델의 변화를 도우는 방향이 아니다.), 학습 자체를 Token 분포로 하는 것이 아니라, Reward가 맞았냐 틀렸냐에 따른 Token trajectory로 수행한다. (즉 출력 토큰의 분포를 전체적으로 보지 않으며, PPO를 사용하더라도 Value Function에 의존하므로, 극히 일부만 보게된다.)

Model Merge의 구조적 단점은 Teacher들을 평균시키거나 혹은 Parameter Anchor를 찾아 파라미터를 직접 수정되는데, 이것은 각 전문가 모델의 output으로 학습되니까, 뭉게지는 부분이 상대적으로 덜 할 것이다.

#### 3.2 Algorithm

![2](./img/2.png)

우선 여기를 이해하려면, GRPO의 Policy Gradient (즉, loss는 됐고, Reward로 어떻게 학습되는데?) 를 알아야 한다.
GRPO는 Reward를 평균-표준편차로 정규화하여 Adv로 변환하고, adv * (각 sequence의 log token확률)의 형태로 broadcast한다. 즉, adv * log '나는' 확률 + adv * log '밥을' 확률 + adv * log '먹었다' 확률 이런 꼴이다.

![3](./img/3.png)

즉, reward가 중요하고, 각 토큰의 log확률은 그라디언트 가중치같은 형태로 사용된다. (맞거나 틀렸을때 얼마만큼 각 토큰에 역전파를 줄 것인지.)
계속 강조하고 싶은 말이지만, GRPO는 token 전체의 확률을 보지 않는다, rollout으로 나온 토큰에 대해서 Adv에 따라 역전파를 진행하게 된다.

(1)의 수식은 Reverse KLD그대로다. teacher * log (student / teacher)

##### 3.2.1 Policy-gradient implementation

(2)의 수식은 Reverse KLD를 Student로 미분하면 나오는 수식이다.

참고로 여기서 log파이세타(yt)는 Student가 뽑은 rollout sequence의 log 토큰 확률이다.
즉, 일반 GRPO에서 예시로 든, '나는', '밥을', '먹었다' 의 log 확률이 되는 것이고, 앞항인 log(교사확률 / 학생확률)을 adv라고 하면, 완벽하게 GRPO의 Policy Gradient와 동치라는 것을 알 수 있다.

그 말은 이제 이 놈의 학습은 앞항인 log(교사확률 / 학생확률)에 달렸다고 보면 되는데, 그것이 이제 수식 (3)을 의미하고, (4)번은 clip한다는 의미다.

GRPO에서 강조했던 것과 달리, 현재 adv는, reward가 중요한 것이 아니라, 실제로 교사와 학생의 출력토큰 차가 얼마나 되느냐에 따라 adv가 정의되는 것과 다름이 없다. (이 부분 좀 소름인듯)

즉 앞에서 계속 강조하던, GRPO와 다르게 이 학습은 밀집된 토큰 단위 지도 신호 라는 것이 여기서 증명된다. (내가 distillation 학습하면서 가장 꼴받았던게 vocab map이 너무 크니까 요즘엔, memory 항상 터지는 문제가 있었고, top-k를 실험한 적이 있었는데, 여기서도 그런 방법을 쓸지 봐야겠다. (학습이 실제로 되긴 됐음. 근데 하위 상위를 같이보면 더 좋지 않았을까 싶었음.))

##### 여기서 궁금한점. 그러면 왠지 Forward KLD는 분모 분자 타겟만 변경되니까는, log(학생확률 / 교사확률)이 adv로 될거같으니까, 쓰면 안될거같은데 그게 맞나?

Forward는 교사가 p, 학생이 q라고 했을때, P * logp/q 이고 reverse는 그 반대니까 q * logq/p니까, 결국 미분할때부터 결과가 달라진다...ㅋㅋ
결과적으로 forward는 log항이 날라가고, adv가 단순히 교사와 학생의 토큰확률 비율차로 귀결된다.

즉, log가 있고 없고 차인데, 0.000몇까지 나올 수 있는 확률 분포 상에서 forward는 adv가 엄청 커질 수도 있다는 점을 명심해야겠다. (즉 선생이 선택한건데 너는 왜 선택안해 이러고 강하게 학습시킨다.)

reverse kld로 학습시킨거는 위의 상황에서는 log씌우니까 상대적으로 선생이 선택한건데 너가 선택 안했어도 좀 혼은 나야겠다. 정도인데, student가 강하게 신호를 줬는데, teacher가 신호를 약하게 준거는 adv가 음으로 엄청 커질 수 있다.

즉 학습의 컨셉이 student가 teacher가 선택 안하는건 완전 선택 안하게 하면서, 선택하는건 적당히 비슷하게 따라가기만 해도 된다는 것 자체도 약간 model seeking인 reverse kld를 잘 해석하게되는 것 아닐지...

##### 3.2.2 Top-K Distillation Implementation

GRPO에서 계속 얘기했지만은, GRPO는 rollout된 하나의 토큰만을 사용한다.

여기서 Teacher의 확률 기준으로 Top-K를 선택하는 방법을 따른다. (이거 위에서 얘기하는 그 방법을 그대로 쓴다.)

![4](./img/4.png)

근데 내가 했던 방식이랑 다르게, 뒤에 항이 추가됐다.

![5](./img/5.png)

확률분포는 전체 합이 1이어야하고, reverse kld를 gradient로 미분할때, 이 전제를 이용해서 상쇄되는 항이 있었다. 근데 Top-K로 자르면 이걸 상쇄시킬 수가 없다.

이 효과는 단순히 미분했을때 1이라서 상쇄되던 항을 미분했을때 역으로 남게해서 없애버리는 효과로 작용한다.

p를 한번 더 더해주는 경우는 p,q가 완전히 동일한경우에도 loss에는 -q가 남게되니까 동일한 p를 빼서 없애주는 효과.

##### 3.2 Infrastructure

Top-K prefill을 효율적으로 얻어내기 위한 어떤 구조가 필요하다고하는데, 구체적인 설명이 작성되어있는 느낌은 아니고, VeRL 라이브러리를 사용하면 고민하지 않아도 될 문제인 것 같아서 여기선 생략하겠다. (학습하는데 gpu가 얼마나 들고 그런 얘기가 아니다.)

대충보면 비동기로 teacher생성을 하게 해서 지연시간을 최소화하는 뭐 그런 느낌인듯...

### 4. Experiments

Model: Qwen3-30B-A3B-Base

Math, Instruction Following, Software Engineering 3개 Task

위에서 얘기한 여러가지 방법론들과 비교함.

평가 수치가 조금 복잡한데 쉽게 설명해서, 방법론의 모델이 Teacher의 몇%를 평균적으로 통합했냐고 보면 된다.

Norm. Score가 높을수록 Student가 Teacher를 잘 학습했으며, 따라서 Teacher model은 당연히 Norm. Score가 1이다.

![6](./img/6.png)

과거 방법론들은 전체적으로 각 능력별 흔들리는 구간이 다르나, MOPD가 가장 안정적으로 학습되었다. (와중에 model merge 학습 1도 안하고 cpu만 있어도 되는데 성능 ㄷㄷ하다.)

Cascade RL은 학습 순서에 따라 각 task 점수가 두드러지게 나타난다.

off policy finetune은 어떤 task는 teacher의 output을 학습하는게 유용하고, 어떤건 그렇지 않다는 것을 보인다.

mix-rl은 그나마 가장 균형잡힌 정도이다. (단, mix rl은 150~180k의 학습데이터를 사용했으나, MOPD는 각 도메인별로 25~30k 정도만 사용하여 훨씬 효과적이었다.)

param merge는 병합 방식에 따라 점수차이가 크게난다.

**또한, MOPD는 309B 모델의 학습에서도 유효하게 작용했다고 한다.**

![7](./img/7.png)

떨어지는 구간도 있는거보면 gradient conflict 문제가 조금 있긴 있는 것 처럼 보인다.

**Top-K 그리고 Teacher를 바꾼 경우**

![8](./img/8.png)

Top-k는 64를 사용한 경우 성능에 큰 차이가 나타나진 않는다.

그리고, Teacher가 더 강력하지만 정책분포가 다른 모델로 학습시켰을때는, 성능이 오히려 떨어진다.

그 이유를 정책분포가 이미 너무 상이하기 때문에, 어떤 방향으로던 gradient 신호를 징벌적으로 받게되면서 모델의 엔트로피가 점점 낮아지는 형태로 보아, 특정 분포로 과하게 수렴되면서 모델이 망가지는 것 같다고 설명한다. (약간 mode seeking하게되는 경향이 생기는듯)

Top-K를 사용하는 경우, 완전히 모델이 수렴하지 못한다고한다.(최적화 실패)

**Multi-round Student-Teacher Evolution**

MOPD 결과로 나온 모델을 student삼아서, RL을 추가로해서 Teacher를 만들고, 그거로 추가적인 Distillation을 수행하는 경우다.

![9](img/9)

MATH과 Instruction Following에 대해서만 추가로 학습을 진행하니까, 해당 점수만 좋아지고, SWE의 Catastropic Forgetting은 또한 심하지 않았다...(MOPD가 미랜가...) 

### Discussion & Conclusion

각 도메인별 RL팀을 나눠서 관리해야할 필요가 있다. -> Teacher는 병렬로 만들 수 있으니까.
(Foundation Training에 욕심을 좀 버리면 모델러들은 이쪽으로 분야가 확장될 가능성도 있겠음.)

각 도메인 팀은 보상함수나 하이퍼 파라미터 등 본인들만의 잣대로 다른 최적화 방해를 무시해도 된다.

학습을 3개 Stage로 하므로, 어느 구간에서 문제가 생긴경우 때에 따라서는 전체 재학습이 아니고 특정 모듈만 다시하면 된다.

이로써 재빠른 LLM 학습에 기여할 수 있다.

## 마치며

Teacher를 서로 각각 다른 GPU 머신에 띄워놓고 학습을 시키면되고, GRPO에서 큰 파이프라인의 차이점이 없다.

GPT-oss를 사용해서 증강한 데이터를 가지고도 학습을 성공적으로 할 수 있음을 보였다. (Appendix에서 다룸)

Reverse KLD가 GRPO Gradient와 수렴하도록 변형되는 수식의 전개도 흥미로웠던 것 같다.

Reward를 사용하지 않는 점에서 GSPO같은 Reward 특화 adv 정규화 방법론을 생각하지 않아도 좋고...

두가지 정도 이상하다고 생각되는 지점은, 이것 역시 kld를 하더라도 결국 배치 평균을 내던 어쩌던 할텐데, length normalization이 없는 점은 좀 아쉬웠고...(verl에는 뭐가 있으려나?)

한가지는 value를 측정할 무언가가 있으면 더 좋을거같은데 하는 생각이 들었다. 왜냐면 지금 학습방법론은 grpo를 모방하긴 했으나, teacher조차도 해당 토큰을 짚어내는게 무조건 맞는건지? 이런걸 좀 고려 안하는거같은데... (이런걸 생각해서 학습데이터를 무조건 teacher 만들었던 것으로 썼을 것 같음.)

뭔가 teacher에 대한 reward, 혹은 student의 value와 teacher의 value를 비교하거나 뭔가 더 부과할 수 있는 방법이 없을지? 이런 부분은 좀 아쉬운 부분인거같다.
