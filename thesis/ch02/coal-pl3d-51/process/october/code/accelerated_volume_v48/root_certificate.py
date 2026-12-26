"""Conservative interval proof that a candidate is NOT a true-SDF root.

Only an interval-certified closer front point permits rejection. Uncertain
candidates remain subject to the original multiple-root rejection. No spatial
tolerance is increased and no two roots are merged by this module.
"""
import math
import mpmath as mp

def certify_nonroot(origin, p0_float, p1_float, segments_float):
    mp.iv.dps = 70
    mp.mp.dps = 80
    iv = mp.iv
    def number(x):
        # Exact binary64 value, not a decimal reinterpretation.
        numerator, denominator = float(x).as_integer_ratio()
        return iv.mpf(numerator)/iv.mpf(denominator)
    vec = lambda x: [number(v) for v in x]
    dot = lambda a,b: sum(x*y for x,y in zip(a,b))
    sub = lambda a,b: [x-y for x,y in zip(a,b)]
    add = lambda a,b: [x+y for x,y in zip(a,b)]
    mul = lambda a,b: [x*b for x in a]
    midpoint = lambda x: (mp.mpf(x.a)+mp.mpf(x.b))/2
    describe = lambda x: [str(mp.mpf(x.a)),str(mp.mpf(x.b))]
    result = dict(proved_nonroot=False, precision_decimal_digits=70,
                  rule='strict interval witness: closest-front distance < absolute increment',
                  candidate_source=origin)
    try:
        p0=vec(p0_float);e=sub(vec(p1_float),p0)
        segments=[[vec(x[0]),vec(x[1])] for x in segments_float]
        a,b=segments[int(origin['segment'])]
        ta,tb,da,db=[number(origin[k]) for k in ['ta','tb','da','db']]
        slope=(db-da)/(tb-ta);intercept=da-slope*ta
        tangent=sub(b,a);length=iv.sqrt(dot(tangent,tangent))
        n=[tangent[1]/length,-tangent[0]/length]
        if origin['kind']=='linear':
            denominator=dot(e,n)+slope
            if denominator.a <= 0 <= denominator.b:
                result['reason']='uncertain linear denominator';return result
            t=-(dot(sub(p0,a),n)+intercept)/denominator
        else:
            if origin.get('quadratic_root_count') != 2 or origin.get('root_slot') not in [0,1] or origin.get('stable_q_sign') not in [-1.,1.]:
                result['reason']='Unrecorded or degenerate quadratic formula branch';return result
            if origin.get('native_mode') != 'stable_quadratic_two' or len(origin.get('native_coefficients',[])) != 3:
                result['reason']='Unrecorded native quadratic mode';return result
            fa,fb,fc=origin['native_coefficients']
            tiny=32*math.ulp(1.)*max(abs(fa),abs(fb),abs(fc),1.e-300)
            fd=fb*fb-4*fa*fc
            if not all(math.isfinite(x) for x in [fa,fb,fc,fd]) or abs(fa)<=tiny or fd<0:
                result['reason']='Native coefficients degenerate or uncertain';return result
            fq=-.5*(fb+math.copysign(math.sqrt(fd),fb))
            if fq==0 or math.copysign(1.,fb)!=origin['stable_q_sign']:
                result['reason']='Native zero-q or inconsistent branch';return result
            endpoint=vec(origin['endpoint']);length2=dot(e,e)
            tref=dot(sub(endpoint,p0),e)/length2
            perpendicular=sub(add(p0,mul(e,tref)),endpoint)
            delta_ref=intercept+slope*tref
            aa=length2-slope*slope;bb=-2*delta_ref*slope
            cc=dot(perpendicular,perpendicular)-delta_ref*delta_ref
            discriminant=bb*bb-4*aa*cc
            if not discriminant.a > 0 or aa.a <= 0 <= aa.b:
                result['reason']='uncertain endpoint roots';return result
            # Replay the original stable-q formula slot explicitly. A nearest
            # floating-point root is not a proof of analytic branch identity.
            q=-iv.mpf('.5')*(bb+number(origin['stable_q_sign'])*iv.sqrt(discriminant))
            if q.a <= 0 <= q.b:
                result['reason']='uncertain stable-q divisor';return result
            t=(q/aa if origin['root_slot']==0 else cc/q)+tref
        if t.a < ta.a or t.b > tb.b:
            result['reason']='root interval outside generating half-edge';return result
        point=add(p0,mul(e,t));delta=intercept+slope*t;delta2=delta*delta
        result.update(root_parameter_interval=describe(t),increment_squared_interval=describe(delta2))
        # For each segment choose an interval enclosure of its closest point.
        # Its distance upper bound is also a valid bound on the whole front.
        for index,(sa,sb) in enumerate(segments):
            tangent=sub(sb,sa);projection=dot(sub(point,sa),tangent)/dot(tangent,tangent)
            if projection.b < 0:
                closest=sa
            elif projection.a > 1:
                closest=sb
            elif projection.a >= 0 and projection.b <= 1:
                closest=add(sa,mul(tangent,projection))
            else:
                # A fixed endpoint remains a valid witness, even if it is not
                # the closest point. This is conservative, not a root snap.
                closest=sa if midpoint(projection)<mp.mpf('.5') else sb
            diff=sub(point,closest);distance2=dot(diff,diff)
            if distance2.b < delta2.a:
                result.update(proved_nonroot=True,witness_segment=index,
                    witness_distance_squared_interval=describe(distance2),
                    reason='An actual old-front point is strictly closer than |delta|; neither sign of true SDF can cancel delta')
                return result
        result['reason']='No strict interval non-root proof; retain candidate'
        return result
    except (ValueError, ZeroDivisionError, OverflowError) as error:
        result['reason']='Interval computation unresolved: '+str(error)
        return result
