from vpython import *
#canvas(background=color.white)


g1 = graph(title=" ",xtitle="t", ytitle="h",width=500, height=250)
f1 = gcurve(color = color.blue)
f2 = gcurve(color=color.red)

G = 6.67e-11
Me = 5.972e24
Re = 6.378e6
rem = 384.4e6
Rm = 1.737e6
Mm = 7.348e22
T = 27.321*24*3600
thetam = 31.8*pi/180
earth = sphere(pos=vector(0,0,0), radius=Re, texture=textures.earth, shininess=0)
earth.rotate(origin=vector(0,0,0), axis=vector(1,0,0), angle=pi/2)
moon = sphere(pos=vector(rem*cos(thetam),rem*sin(thetam),0), radius=2*Rm,shininess=0,make_trail=False)
v0 = 2*pi*rem/T
v0 = sqrt(G*Me/rem)

moon.p = Mm*vector(-v0*sin(thetam),v0*cos(thetam),0)
rp = 185e3+Re
#ra = 2250e3+Re
ra = 74e6+Re
a = (ra+rp)/2
vp = sqrt(G*Me*(2/rp-1/a))
print("vp = ",vp)
artemis=sphere(pos=vector(0,-rp,0), radius=Re/30, color=color.magenta, make_trail=True)
m = 1
va0 = 26000e3/3600 #km/hr
print(va0)
artemis.p = m*vector(vp,0,0)

#earth.visible=False
#moon.visible=False
#artemis.visible=False


t = 0
dt = 5
tdelay = .129*3600
vtl = 10850
tlaunch = 25*3600 + tdelay
while t<tdelay:
    rate(1700)
    Fm = -G*Mm*Me*norm(moon.pos)/mag(moon.pos)**2
    Fa = -G*Me*m*norm(artemis.pos)/mag(artemis.pos)**2
    moon.p = moon.p + Fm*dt
    moon.pos = moon.pos + moon.p*dt/Mm
    #artemis.p = artemis.p + Fa*dt
    #artemis.pos = artemis.pos + artemis.p*dt/m

    t = t + dt
#tlaunch = 24.5*3600+tdelay
while t<tlaunch:
    rate(1700)
    Fm = -G*Mm*Me*norm(moon.pos)/mag(moon.pos)**2
    Fa = -G*Me*m*norm(artemis.pos)/mag(artemis.pos)**2
    moon.p = moon.p + Fm*dt
    moon.pos = moon.pos + moon.p*dt/Mm
    artemis.p = artemis.p + Fa*dt
    artemis.pos = artemis.pos + artemis.p*dt/m
    h = mag(artemis.pos)-Re
    #f1.plot(artemis.pos.x,artemis.pos.y)
    #f2.plot(moon.pos.x,moon.pos.y)
    t = t + dt

#vtl = 10850
artemis.p = m*vtl*norm(artemis.p)
while t<93*3600:
    rate(1700)
    Fm = -G*Mm*Me*norm(moon.pos)/mag(moon.pos)**2
    ram = artemis.pos-moon.pos
    if mag(ram)<2*Rm:
        dt = 2
    Fa = -G*Me*m*norm(artemis.pos)/mag(artemis.pos)**2-G*Mm*m*norm(ram)/mag(ram)**2
    moon.p = moon.p + Fm*dt
    moon.pos = moon.pos + moon.p*dt/Mm
    artemis.p = artemis.p + Fa*dt
    artemis.pos = artemis.pos + artemis.p*dt/m
    h = mag(artemis.pos)-Re
   
    f1.plot(artemis.pos.x,artemis.pos.y)
    f2.plot(moon.pos.x,moon.pos.y)
    t = t + dt
