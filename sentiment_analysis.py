"""C7: synthetic candidate feedback. Run python sentiment_analysis.py after C5 and C6."""
from svm_classifier import DATA, SEED, fit_svm, scores, write
from neural_network import fit_nn, forward
from word2vec_experiment import pool
import random
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import normalize
from gensim.models import Word2Vec

OUT=DATA/'c7'
# AI-authored templates. Each block contains five contexts, followed by five
# positive|negative pairs. Both polarities and all variants stay together.
BLOCKS="""the phone screen|the panel interview|the technical interview|the final meeting|the video interview
I felt welcome during {}.|I felt unwelcome during {}.
The questions in {} were fair and relevant.|The questions in {} were unfair and confusing.
I had enough time to answer during {}.|I was rushed through every answer during {}.
Nobody interrupted me during {}.|I kept getting interrupted during {}.
I was nervous about {}, but the team put me at ease.|I was excited about {}, but the team made me uncomfortable.

the recruiter|the hiring manager|the coordinator|the interviewer|the team lead
{} was patient with my questions.|{} was impatient with my questions.
{} replied promptly when I asked for help.|{} never replied when I asked for help.
I appreciated how clearly {} explained the process.|I was frustrated by how poorly {} explained the process.
{} listened carefully and treated me with respect.|{} ignored my concerns and spoke over me.
{} did not pressure me into a decision.|{} pressured me to decide immediately.

the application form|the booking page|the candidate portal|the assessment site|the careers page
{} was easy to use on my phone.|{} was difficult to use on my phone.
I had no trouble using {}.|I had constant trouble using {}.
{} loaded quickly every time.|{} kept freezing and losing my progress.
It was clear what to do next on {}.|It was not clear what to do next on {}.
I got stuck on {}, but support fixed it quickly.|I got stuck on {} and support never responded.

my work sample|my presentation|my coding exercise|my writing task|my case study
The feedback on {} was specific and useful.|The feedback on {} was vague and useless.
I appreciated the detailed comments on {}.|I was disappointed by the lack of comments on {}.
I received helpful advice about improving {}.|I never received the promised advice about improving {}.
Their review of {} felt fair.|Their review of {} did not feel fair.
Even though I was rejected, the notes on {} helped me.|Even though I passed, the notes on {} were confusing.

the interview time|the start date|the next step|the meeting location|the decision date
I received a clear update about {}.|I received conflicting updates about {}.
They confirmed {} promptly.|They did not confirm {} as promised.
I never had to chase anyone about {}.|I had to chase three people about {}.
I was pleased they checked with me before changing {}.|I was frustrated they changed {} without warning.
My question about {} was answered within minutes.|My question about {} was ignored for weeks.

the salary range|the shift pattern|the travel requirement|the training period|the remote work policy
They were honest about {} from the start.|They hid the details about {} until the last minute.
The explanation of {} was helpful.|The explanation of {} was not helpful.
What they told me about {} matched the advert.|What they told me about {} contradicted the advert.
I got a clear answer when I asked about {}.|I got a vague answer when I asked about {}.
I appreciated the transparency around {}.|I was disappointed by the lack of transparency around {}.

my request to reschedule|my accessibility request|my request for a later slot|my request for a video call|my request for written instructions
They handled {} with care.|They dismissed {} without explanation.
The response to {} was quick and helpful.|The response to {} was late and unhelpful.
I was pleased that {} was taken seriously.|I was upset that {} was ignored.
They found a good solution after {}.|They made things more difficult after {}.
I did not feel judged for making {}.|I felt judged for making {}.

the written test|the practical task|the online quiz|the group exercise|the timed assessment
The instructions for {} were clear and concise.|The instructions for {} were confusing and incomplete.
I found {} relevant to the job.|I found {} unrelated to the job.
The time limit for {} was reasonable.|The time limit for {} was unreasonable.
I had no technical issues during {}.|I had repeated technical issues during {}.
{} was challenging but fair.|{} was challenging and unfair."""

def make_data():
    rng=random.Random(SEED)
    groups=[]
    for block in BLOCKS.split('\n\n'):
        contexts,*lines=block.splitlines()
        for pair in lines:
            groups.append((contexts.split('|'),pair.split('|')))
    assert len(groups)==40
    order=list(range(40))
    rng.shuffle(order)
    rows=[]
    for i,(contexts,templates) in enumerate(groups):
        split='train' if i in order[:28] else 'validation' if i in order[28:34] else 'test'
        for context in contexts:
            for label,template in zip([1,-1],templates):
                text=template.format(context)
                rows.append(dict(group=i+1,split=split,text=text[0].upper()+text[1:],label=label))
    rng.shuffle(rows)
    assert len(set(r['text'] for r in rows))==len(rows)==400
    assert all(len({r['split'] for r in rows if r['group']==g})==1 for g in range(1,41))
    return rows

def tokenize(text):
    # Keep negators and add a local feature for the word immediately after each cue.
    words=re.findall('[a-z]+',text.lower())
    tokens=[]
    for i,w in enumerate(words):
        tokens.append(w)
        if i and words[i-1] in {'no','never','not','without','nobody'}:
            tokens.append('neg_'+w)
    return tokens

def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)
    data=make_data()
    write(OUT/'feedback.csv',data)
    parts=[[r for r in data if r['split']==s] for s in ('train','validation','test')]
    y,t,u=[np.array([r['label'] for r in part]) for part in parts]
    docs=[list(map(lambda r:tokenize(r['text']),part)) for part in parts]
    print('Synthetic texts by split (train, validation, test):',*[len(p) for p in parts])
    tf=TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,ngram_range=(1,2))
    tf.fit([' '.join(d) for d in docs[0]])
    sparse=[tf.transform([' '.join(d) for d in part]) for part in docs]
    # Fit on feedback only. CV text omits many sentiment-bearing words.
    wv=Word2Vec(sentences=docs[0],sg=1,vector_size=50,window=3,min_count=1,
                epochs=40,seed=SEED,workers=1,sample=0,sorted_vocab=1).wv
    dense=[normalize(np.stack([pool(d,wv) for d in part])) for part in docs]
    coverage=[]
    for split,part,m in zip(['train','validation','test'],docs,sparse):
        tokens=[w for d in part for w in d]
        coverage.append(dict(split=split,examples=len(part),negative=sum(r['label']==-1 for r in data if r['split']==split),
            mean_tokens=len(tokens)/len(part),tfidf_sparsity=1-m.nnz/(m.shape[0]*m.shape[1]),
            oov_fraction=sum(w not in wv for w in tokens)/len(tokens),
            all_oov=sum(all(w not in wv for w in d) for d in part)))
    write(OUT/'coverage.csv',coverage)
    results=[]
    predictions=[]
    matrices=[]
    print('Model           Val F1   Test F1   Negative recall')
    for feature,(X,V,T) in [('TF-IDF',[m.toarray() for m in sparse]),('Word2Vec',dense)]:
        # Fixed C5 learning rate and regularisation. Choose epochs using validation only.
        _,_,hist=fit_svm(X,y,V,t,.05,60,.0001)
        ep=max(hist,key=lambda h:(h['val_f1'],h['val_accuracy'],-h['epoch']))['epoch']
        w,b,_=fit_svm(X,y,V,t,.05,ep,.0001)
        params,chosen,_=fit_nn(X,y,V,t)
        for model,epoch,dev,test in [('SVM',ep,V@w+b,T@w+b),
                ('NN',chosen['epoch'],forward(V,params)[1],forward(T,params)[1])]:
            name=feature+' '+model
            val_f1=scores(t,dev)[1]
            pred=np.where(test>=0,1,-1)
            cm=confusion_matrix(u,pred,labels=[-1,1])
            matrices.append((name,cm))
            tn,fp,fn,tp=map(int,cm.ravel())
            f1=scores(u,test)[1]
            assert np.isclose(f1,f1_score(u,pred,average='macro')) and cm.sum()==len(u)
            results.append(dict(model=name,epoch=epoch,val_macro_f1=val_f1,test_macro_f1=f1,
                negative_recall=tn/(tn+fp),tn=tn,fp=fp,fn=fn,tp=tp))
            print(f'{name:15} {val_f1:.4f}   {f1:.4f}    {tn/(tn+fp):.4f}')
            for row,p in zip(parts[2],pred):
                predictions.append(dict(model=name,**row,prediction=int(p),error=int(row['label']!=p)))
    write(OUT/'results.csv',results)
    write(OUT/'predictions.csv',predictions)
    fig,axes=plt.subplots(2,2,figsize=(8,7),layout='constrained')
    for ax,(name,cm) in zip(axes.flat,matrices):
        ax.imshow(cm,cmap='Blues',vmin=0,vmax=30)
        for (i,j),n in np.ndenumerate(cm):
            ax.text(j,i,str(n),ha='center',va='center',fontsize=15,color='white' if n>16 else '#102542')
        ax.set_xticks([0,1],['Negative','Positive'])
        ax.set_yticks([0,1],['Negative','Positive'])
        ax.set(title=name,xlabel='Predicted',ylabel='Actual')
    fig.suptitle('Synthetic feedback | 60 held-out texts',fontsize=15)
    fig.savefig(OUT/'confusion_matrices.png',dpi=150)
    plt.close(fig)
    print('Results saved in data/c7')

if __name__=='__main__':
    run()
