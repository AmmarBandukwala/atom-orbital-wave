/* shaders.js — GLSL sources for the volumetric raymarcher and probability particles.
   Note: three.js compiles ShaderMaterials as GLSL ES 3.00 on WebGL2 but does not set a
   default precision for sampler3D — hence the explicit precision statement below. */

export const VOLUME_VERT = `varying vec4 vClip;
  void main(){ vClip=gl_Position; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }`;

export const VOLUME_FRAG = `
  precision highp sampler3D;
  varying vec4 vClip;
  uniform sampler3D uTex; uniform mat4 uInvVP; uniform mat4 uInvModel;
  uniform float uSuper,uPhase,uCos,uSin,uA1,uA2,uM1,uM2,uC,uRhoMax;
  uniform float uContrast,uExposure,uAbsorb,uHueA,uHueB;
  vec3 hsv2rgb(vec3 c){ vec3 p=abs(fract(c.xxx+vec3(0.,2./3.,1./3.))*6.-3.)+1.;
    return c.z*mix(vec3(1.),clamp(p-1.,0.,1.),c.y); }
  void main(){
    vec4 P1=uInvVP*vClip; P1/=P1.w;
    vec4 P2=uInvVP*vec4(vClip.xy,1.,1.); P2/=P2.w;
    vec3 q1=(uInvModel*P1).xyz, q2=(uInvModel*P2).xyz;
    vec3 rd=q2-q1; float len=length(rd);
    if (len<1e-8){ gl_FragColor=vec4(0.); return; }
    rd/=len;
    vec3 t1=(-0.5-q1)/rd, t2=(0.5-q1)/rd;
    float tmin=max(max(min(t1.x,t2.x),min(t1.y,t2.y)),min(t1.z,t2.z));
    float tmax=min(min(max(t1.x,t2.x),max(t1.y,t2.y)),max(t1.z,t2.z));
    float tLo=max(tmin,0.);
    if (tmax<=tLo){ gl_FragColor=vec4(0.); return; }
    const float STEPS=150.;
    float dt=(tmax-tLo)/STEPS;
    float a=0.; vec3 sum=vec3(0.);
    for (float t=tLo+0.5*dt; t<tmax; t+=dt){
      vec4 s=texture(uTex,clamp(q1+rd*t,-0.5,0.5)+0.5);
      float d,hue;
      if (uSuper<0.5){ d=s.r; hue=fract(s.g+uPhase); }
      else {
        float a1=uA1*uA1*uM1*s.r;
        float a2=uA2*uA2*uM2*s.g;
        d=max(a1+a2+2.*uA1*uA2*(uCos*s.b+uSin*s.a),0.)/uRhoMax;
        hue=mix(uHueA,uHueB,clamp(a2/(a1+a2+1e-6),0.,1.));
      }
      d*=smoothstep(0.,0.05,t-tLo)*smoothstep(0.,0.05,tmax-t);
      vec3 col=hsv2rgb(vec3(hue,0.78,1.));
      col=mix(col,vec3(1.,0.96,0.92),smoothstep(0.55,1.,d)*0.55);
      float dd=pow(clamp(d,0.,1.),uContrast);
      sum+=(1.-a)*col*dd*uExposure;
      a+=(1.-a)*clamp(dd*uAbsorb,0.,1.);
      if (a>0.985) break;
    }
    vec3 c=pow(vec3(1.-exp(-1.7*sum)),vec3(0.4545));
    gl_FragColor=vec4(c,a);
  }`;

export const PARTICLE_VERT = `attribute float aPhase; attribute float aDom; attribute float aSeed;
  uniform float uSuper,uPhase,uTime; varying float vPh,vDom,vSeed;
  void main(){ vPh=aPhase+uPhase; vDom=aDom; vSeed=aSeed;
    vec4 mv=modelViewMatrix*vec4(position,1.);
    float tw=0.72+0.28*sin(uTime*2.5+aSeed*47.0);
    gl_PointSize=min(26.0,0.9*tw*(160.0/max(1.0,-mv.z)));
    gl_Position=projectionMatrix*mv; }`;

export const PARTICLE_FRAG = `varying float vPh,vDom,vSeed; uniform float uSuper,uHueA,uHueB,uAlpha;
  vec3 hsv2rgb(vec3 c){ vec3 p=abs(fract(c.xxx+vec3(0.,2./3.,1./3.))*6.-3.)+1.;
    return c.z*mix(vec3(1.),clamp(p-1.,0.,1.),c.y); }
  void main(){ vec2 p=gl_PointCoord*2.-1.; float r2=dot(p,p);
    if (r2>1.) discard;
    float al=exp(-3.2*r2)*uAlpha;
    float hue=uSuper<0.5?fract(vPh):mix(uHueA,uHueB,vDom);
    vec3 c=pow(hsv2rgb(vec3(hue,0.85,1.))*al*2.2,vec3(0.4545));
    gl_FragColor=vec4(c,al); }`;
