import numpy as np
import inspect
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap
from matplotlib.widgets import Slider, Button, RadioButtons, TextBox
for key in plt.rcParams:
    if key.startswith('keymap.'):
        plt.rcParams[key] = []


#settings
funStr = 'lambda x, y, z: (np.sin(y) - 0.2*x, np.sin(z) - 0.2*y, np.sin(x) - 0.2*z)'
fun = eval(funStr,{'np': np, **vars(np)}) # vector field; look out for undefined points bc it'll mess with the colors (ie. sqrt of abs(n) instead of n)
#fun = lambda x, y, z: (-1.4*x - 4*y - 4*z - y**2, -1.4*y - 4*z - 4*x - z**2, -1.4*z - 4*x - 4*y - x**2)

eulerson = False

dt = 0.005 # time step

lim = 8 # limit for plot axes
dlim = lim # distance limit for repositioning particles
speedlim = 0.1 # minimum speed for particles to be repositioned

npart = 1000 # number of particles
partsize = 2 # size of particles

streak = 0.3 # length of streaks relative to speed
linewidth = partsize # width of the streaks
alpha = 0.2 # opacity of streaks

color = 'viridis'
reverse = False # reverse the color map ? not implemented 
cmap = color if color in plt.colormaps() else ListedColormap([color]) ## color as colormap if you want a single color
cmap = plt.get_cmap(cmap).reversed() if reverse else cmap
facecolor = 'black' # background color
axiscolor = 'grey' # self explanatory
axisclear = False

zoom = 1 # guess
screen_ratio = 16 / 9

## function defs

def f(p):
    x = p[:, 0]
    y = p[:, 1]
    z = p[:, 2]
    return np.column_stack(np.broadcast_arrays(x, *fun(x, y, z))[1:])

def mag(p): return np.sqrt(p[:, 0]**2 + p[:, 1]**2 + p[:, 2]**2)

def segments(p, streak):
    tail = p - f(p) * streak
    return np.stack((tail, p), axis=1)

def eulers(p, dt): p+=f(p)*dt; return p

def rk(p, dt):
    k1 = f(p)
    k2 = f(p + k1/2 * dt)
    k3 = f(p + k2/2 * dt)
    k4 = f(p + k3 * dt)
    p += (k1 + 2 * (k2 + k3) + k4)/6 * dt
    return p

# particle position

part_position = np.random.normal(loc = 0, scale = lim/3, size = (npart, 3)) #lim/3 so no automatically repositioned particles 

# figure stuff

fig, ax = plt.subplots(subplot_kw={'projection': '3d'})

ax.set_position([0, -(screen_ratio - 1) / 2, 1, screen_ratio])

ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_zlim(-lim, lim)

## figure settings (cosmetic)

ax.set_facecolor(facecolor)
fig.patch.set_facecolor(facecolor)
ax.set_axis_off() # NO GRID LINES 
ax.set_box_aspect(None, zoom=zoom)

x_axis, = ax.plot([-lim, lim], [0, 0], [0, 0], color=axiscolor)
y_axis, = ax.plot([0, 0], [-lim, lim], [0, 0], color=axiscolor)
z_axis, = ax.plot([0, 0], [0, 0], [-lim, lim], color=axiscolor)

x_text = ax.text(lim+0.2, 0, 0, "X", color = axiscolor, fontsize = 12)
y_text = ax.text(0, lim+0.2, 0, "Y", color = axiscolor, fontsize = 12)
z_text = ax.text(0, 0, lim+0.2, "Z", color = axiscolor, fontsize = 12)

axis_lines = [x_axis, y_axis, z_axis]

axis_text = [x_text, y_text, z_text]

# add tick marks and add that to axis_text, then make axistext_clear 

# trails

start_speed = mag(f(part_position))
vmax = np.percentile(start_speed, 95) # max velocity for color scaling
vmin = np.percentile(start_speed, 0) # !^

lines = Line3DCollection(segments(part_position, streak), cmap=cmap, linewidth=linewidth, alpha=alpha)
lines.set_array(start_speed) # array for color mapping
lines.set_clim(vmin, vmax)
ax.add_collection3d(lines)

# first plot
scat = ax.scatter(part_position[:,0], part_position[:,1], part_position[:,2], s=partsize, c=start_speed, cmap=cmap, vmin=vmin, vmax=vmax)

# interactive stuff

x, w = 0.04, 0.12   
box  = fig.add_axes([x, 0.020, w, 0.015])
box2 = fig.add_axes([x, 0.045, w, 0.015])
box3 = fig.add_axes([x, 0.070, w, 0.015])
box4 = fig.add_axes([x, 0.095, w, 0.015])
box5 = fig.add_axes([x, 0.120, w, 0.015])
box6 = fig.add_axes([x, 0.150, w, 0.025])
box7 = fig.add_axes([x, 0.185, w, 0.025])
box9 = fig.add_axes([x, 0.220, w, 0.050])
box8 = fig.add_axes([x, 0.280, w, 0.200])
eulersonBox = fig.add_axes([x, 0.25, w, 0.025])
hide_box = fig.add_axes([0.005, 0.005, 0.025, 0.015])
funxbox = fig.add_axes([x, 0.600, w, 0.020])
funybox = fig.add_axes([x, 0.550, w, 0.020])
funzbox = fig.add_axes([x, 0.500, w, 0.020])
for b in (box, box2, box3, box4, box5):
    b.set_axis_off()
    b.patch.set_alpha(0)
    
xcomp = TextBox(funxbox, 'x', '')
ycomp = TextBox(funybox, 'y', '')
zcomp = TextBox(funzbox, 'z', '')

def subtext(event, comp):
    global funStr, fun
    if comp.text == '': print('empty text!'); return
    test = 0 if comp == xcomp else (1 if comp == ycomp else 2)
    try:
        testStr = funStr
        testStr = testStr.split(":", 1)[1].split('#', 1)[0].strip()
        testStr = testStr[1:-1]
        testStr = testStr.split(',')
        
        testStr[test] = comp.text.replace('^', '**')
        testStr = 'lambda x, y, z: ('+ ','.join(testStr) +')'
        
        newFun = eval(testStr, {'np': np, **vars(np)})
        newFun(1, 1, 1)
        funStr = testStr
        fun = newFun
    except (Exception) as e:
        print(e)

for text in (xcomp, ycomp, zcomp):
    text.on_submit(lambda event, comp = text: subtext(event, comp))
    
## sliders

dt_slider = Slider(box, 'dt', 0, 0.15, valinit=dt)
alpha_slider = Slider(box2, 'alpha', 0, 1, valinit=alpha)
partsize_slider = Slider(box3, 'partsize', 0, 10, valinit=partsize)
streak_slider = Slider(box4, 'streak', 0, 0.25, valinit=streak)
npart_slider = Slider(box5, 'npart', 1, 2500, valinit=npart, valstep=1)

## buttons

color_buttons = RadioButtons(box8, ('cool', 'spring', 'plasma', 'viridis','hsv', 'pink', 'white', 'red', 'blue', 'black'), active = 3, useblit=False)
box8.set_visible(False) ## too much lag (will overlap with rk vs euler button if true)
bgcolor_buttons = RadioButtons(box9, ('white', 'black'), active = 1, useblit=False)
box9.set_visible(False) ## ^^ 

def change_bgcolor(event=None):
    global facecolor
    facecolor = bgcolor_buttons.value_selected
    style_widgets()

bgcolor_buttons.on_clicked(change_bgcolor)


def change_color(event=None):
    global color, cmap
    color = color_buttons.value_selected
    cmap = color if color in plt.colormaps() else ListedColormap([color])
    scat.set_cmap(cmap); lines.set_cmap(cmap)

color_buttons.on_clicked(change_color)

axisclear_button = Button(box7, 'axisclear', color='black' if axisclear else axiscolor)

def aclear(event=None):
    global axisclear
    axisclear = not axisclear

axisclear_button.on_clicked(aclear)

refreshButton = Button(box6, 'refresh')

def refresh(event=None):
    global scat, lines, part_position
    lines.remove()
    scat.remove()
    
    npart = npart_slider.val
    part_position = np.random.normal(loc = 0, scale = lim/3, size = (npart, 3))

    speed = mag(f(part_position))
    
    lines = Line3DCollection(segments(part_position, streak_slider.val), cmap=cmap, linewidth=partsize_slider.val, alpha=alpha_slider.val)
    ax.add_collection3d(lines)
    scat = ax.scatter(part_position[:,0], part_position[:,1], part_position[:,2], s=partsize_slider.val, c=speed, cmap=cmap, vmin=vmin, vmax=vmax)

refreshButton.on_clicked(refresh)


eulersonButton = Button(eulersonBox, 'Euler' if eulerson else 'RK')

def funcChange(event=None):
    global eulerson
    eulerson = not eulerson
    eulersonButton.label.set_text('Euler' if eulerson else 'RK')

eulersonButton.on_clicked(funcChange)
## hide button

hidden = False
hide_button = Button(hide_box, 'hide')
hide_button.label.set_fontsize(8)
control_boxes = [box, box2, box3, box4, box5, box6, box7, funxbox, funybox, funzbox, eulersonBox]
control_widgets = [dt_slider, alpha_slider, partsize_slider, streak_slider, eulersonButton, npart_slider, refreshButton, axisclear_button, color_buttons, bgcolor_buttons, xcomp, ycomp, zcomp]

def toggle_hide(event=None):
    global hidden
    hidden = not hidden
    for b in control_boxes:
        b.set_visible(not hidden)
    hide_button.label.set_text('show' if hidden else 'hide')
    for wdg in control_widgets:
        wdg.active = not hidden

hide_button.on_clicked(toggle_hide)

## styling

def bw(boo): return 'white' if boo else 'black'

def style_widgets():
    test = facecolor == 'black'

    for slider in (dt_slider, alpha_slider, partsize_slider, streak_slider, npart_slider):
        slider._handle.set_visible(False)
        slider.track.set_facecolor(bw(not test))
        slider.poly.set_facecolor(bw(test))
        slider.label.set_color(bw(test))
        slider.valtext.set_color(bw(test))

    for radio in (color_buttons, bgcolor_buttons):
        radio.ax.set_facecolor('none')  
        for spine in radio.ax.spines.values():
            spine.set_visible(False)  
        radio.set_label_props({'color': [bw(test)] * len(radio.labels)})
        radio.set_radio_props({'edgecolor': bw(test)})  
        radio.activecolor = bw(test)  
        radio._buttons.set_facecolor(['none' if i != radio.index_selected else bw(test) for i in range(len(radio.labels))])

    for button in (axisclear_button, refreshButton, hide_button, eulersonButton):
        button.color = (0, 0, 0, 0)  
        button.hovercolor = (0, 0, 0, 0)
        button.ax.set_facecolor('none')
        button.label.set_color(bw(test))
        for spine in button.ax.spines.values():
            spine.set_edgecolor(bw(test))  

    for tb in (xcomp, ycomp, zcomp):
        tb.color = (0, 0, 0, 0)  
        tb.hovercolor = (0, 0, 0, 0)
        tb.ax.set_facecolor('none')
        tb.label.set_color(bw(test))
        tb.text_disp.set_color(bw(test))
        tb.cursor.set_color(bw(test))
        for spine in tb.ax.spines.values():
            spine.set_edgecolor(bw(test))  

style_widgets()

## scroll 

def scroll(event):
    global zoom
    zoom *= 1.1 if(event.button == 'up') else (10/11)
    

fig.canvas.mpl_connect('scroll_event', scroll)

#animation stuff

def update(frame):
    global part_position, vmin, vmax
    dt = dt_slider.val
    alpha = alpha_slider.val
    partsize = partsize_slider.val
    streak = streak_slider.val

    scat.set_sizes([partsize])
    lines.set_alpha(alpha)
    lines.set_linewidth(partsize)

    eulers(part_position, dt) if eulerson else rk(part_position, dt)


    d = mag(part_position)
    speed = mag(f(part_position))
    repos = (d > dlim) | (speed < speedlim) | ~np.isfinite(speed) # if ball is too far or too slow respawn

    part_position[repos] = np.random.normal(loc=0, scale=lim/3, size=(repos.sum(), 3))

    speed = mag(f(part_position)) # find updated speeds
    
    vmax = np.percentile(speed, 95) 
    vmin = np.percentile(speed, 0)

    c = ListedColormap(['white']) if np.isclose(vmax, vmin) else cmap

    scat.set_cmap(c); lines.set_cmap(c)

    for line in axis_lines:
        line.set_visible(not axisclear)
    axisclear_button.label.set_text('show axis' if axisclear else 'axis clear')

    # update trails and particles and their colors
    lines.set_segments(segments(part_position, streak)) 
    lines.set_clim(vmin=vmin, vmax=vmax)
    lines.set_array(speed)
    
    ax.set_facecolor(facecolor)
    fig.patch.set_facecolor(facecolor)
    ax.set_box_aspect(None, zoom=zoom)
    
    scat._offsets3d = (part_position[:, 0], part_position[:, 1], part_position[:,2])
    scat.set_clim(vmin=vmin, vmax=vmax)
    scat.set_array(speed)

ani = FuncAnimation(
    fig,
    update,
    frames=144,
    interval=10,
)

plt.get_current_fig_manager().full_screen_toggle() # optional i turned this on for testing
plt.show()
